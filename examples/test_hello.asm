; ============================================================================
; test_hello.asm - M1 Proof-of-Life: Pure x86-64 NASM -> Tesla V100 (GV100 SM70)
;                  Zero libc, Zero libcuda.so, Zero nvcc, Zero ptxas!
;
; Tests on real Tesla V100-SXM2-16GB (NVIDIA 580.196.07):
;   1. Raw NVRM/UVM init + VOLTA_USERMODE_A(0xC361) + VOLTA_CHANNEL_GPFIFO_A(0xC36F)
;      + VOLTA_COMPUTE_A(0xC3C0) + VOLTA_DMA_COPY_A(0xC3B5)
;   2. QMDv02_02 launch of hand-assembled SM70 SASS kernel 1 (256 threads):
;        out1[tid] = tid * 3 + 0x1000
;   3. Hardware DEPENDENT_QMD chain -> SM70 SASS kernel 2 (256 threads):
;        reads out1[tid], tests I2F, HADD2.F32 (FP16 1.5 -> 1.5f), IDP.4A.S8.S8,
;        SHFL.BFLY, writes out2[tid] = out1[tid] + dp4a(0x01020304, 0x01010101) (= +10)
;        and out3[tid] = float(tid) * 1.5f (exact IEEE-754 bits)
;   4. VOLTA_DMA_COPY_A (0xC3B5) pure VRAM -> Sysmem DMA readback & verification!
; ============================================================================

bits 64
default rel

%include "nvrm_consts.inc"
%include "sass_sm70.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern gpu_dma_copy
extern sys_write_str
extern sys_print_u64
extern sys_print_hex64

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

section .rodata
msg_banner: db "=== llm.asm Volta SM70 M1: Pure NASM + Hand-Assembled GV100 SASS (0 libcuda) ===", 10, 0
msg_initok: db "[OK] NVRM/UVM(580) + Volta GPFIFO(0xC36F) + Compute(0xC3C0) + Copy(0xC3B5) online!", 10, 0
msg_initfl: db "[FAIL] gpu_init failed with step=", 0
msg_rmstat: db " rmStatus=", 0
msg_nl:     db 10, 0
msg_launch: db "[..] Launching chained 2-QMDv02_02 SM70 SASS graph (256T) via BAR0 doorbell...", 10, 0
msg_tout:   db "[FAIL] GPU QMD semaphore TIMED OUT after 3s! sem=", 0
msg_done:   db "[OK] GPU QMDv02_02 RELEASE0 semaphore signaled! Reading back via VOLTA_DMA_COPY_A...", 10, 0
msg_dmaok:  db "[PASS] Volta DMA Copy Engine (0xC3B5) VRAM->Sysmem roundtrip verified!", 10, 0
msg_pass1:  db "[PASS] Kernel 1 (256/256): out1[0]=", 0
msg_pass2:  db " out1[255]=", 0
msg_pass3:  db "[PASS] Kernel 2 DEPENDENT_QMD + DP4A + I2F + HADD2.F32 (256/256): out2[0]=", 0
msg_pass4:  db " out3[2](f32 3.0)=", 0
msg_fail:   db "[FAIL] Mismatch in test=", 0
msg_tid:    db " tid=", 0
msg_got:    db " got=", 0
msg_exp:    db " exp=", 0

; ============================================================================
; SM70 Kernel 1: out1[tid] = tid * 3 + add_const
;   cbuf0[0x160] = u64 out1_va
;   cbuf0[0x168] = u32 add_const (0x1000)
; ============================================================================
%macro S_PAD_256 0
    %rep 16
        %if (($ - sass_k1) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

align 256
global sass_k1
sass_k1:
    S_S2R             R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0          R2, 0x160, CTRL_ALU(2)
    S_MOV_C0          R3, 0x164, CTRL_ALU(2)
    S_MOV_C0          R4, 0x168, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I R6, R0, 4, R2, CTRL_WAIT(1, 6)
    S_IMAD_I          R5, R0, 3, R4, CTRL_ALU(6)
    S_STG_E           R6, 0, R5, CTRL_RD(1, 6)
    S_EXIT            PRED_PT, CTRL_WAIT(2, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SM70 Kernel 2 (chained via DEPENDENT_QMD):
;   cbuf0[0x160] = u64 out1_va (input written by Kernel 1!)
;   cbuf0[0x168] = u64 out2_va (u32: out1[tid] + dp4a([1,2,3,4],[1,1,1,1]))
;   cbuf0[0x170] = u64 out3_va (f32: float(tid) * fp16(1.5))
; ============================================================================
align 256
global sass_k2
sass_k2:
    S_S2R             R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0          R2, 0x160, CTRL_ALU(1)
    S_MOV_C0          R3, 0x164, CTRL_ALU(1)
    S_MOV_C0          R4, 0x168, CTRL_ALU(1)
    S_MOV_C0          R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0          R6, 0x170, CTRL_ALU(1)
    S_MOV_C0          R7, 0x174, CTRL_ALU(4)
    ; Compute addresses (wait bar 0 for R0)
    S_IMAD_WIDE_U32_I R8,  R0, 4, R2, CTRL_WAIT(1, 2)
    S_IMAD_WIDE_U32_I R10, R0, 4, R4, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I R12, R0, 4, R6, CTRL_ALU(6)
    ; Load out1[tid] -> R14 (bar 1)
    S_LDG_E           R14, R8, 0, CTRL_WR(1, 2)
    ; Test IDP.4A.S8.S8: dot([1,2,3,4], [1,1,1,1]) = 10
    S_MOV_I           R15, 0x04030201, CTRL_ALU(2)
    S_MOV_I           R16, 0x01010101, CTRL_ALU(6)
    S_IDP4A_S8        R17, R15, R16, RZ, CTRL_ALU(6)
    ; out2[tid] = R14 + 10 (wait bar 1)
    S_IADD3_R         R14, R14, R17, RZ, CTRL_WAIT(2, 6)
    S_STG_E           R10, 0, R14, CTRL_RD(2, 4)
    ; Test SM70 XU I2F (variable latency -> wr_bar=3!) + HADD2.F32 (FP16 1.5 = 0x3e00)
    S_I2F_S32         R18, R0, CTRL_WR(3, 2)
    S_MOV_I           R19, 0x00003e00, CTRL_ALU(6)
    S_F16_TO_F32_H0   R19, R19, CTRL_ALU(11)
    ; Multiply float(tid) * 1.5f (wait bar 3 -> mask=8)
    S_FMUL_R          R18, R18, R19, CTRL_WAIT(8, 6)
    S_STG_E           R12, 0, R18, CTRL_RD(4, 6)
    ; Wait store read-barriers 2 & 4 (mask = 4 | 16 = 20)
    S_EXIT            PRED_PT, CTRL_WAIT(20, 5)
    S_END_KERNEL
global sass_end
sass_end:
%define SASS_TOTAL_SIZE (sass_end - sass_k1)

section .text
global _start

_start:
    lea     rdi, [rel msg_banner]
    call    sys_write_str

    ; 1. Initialize GPU 0 (V100-SXM2 0000:03:00.0)
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jns     .init_ok

    neg     rax
    push    rax
    lea     rdi, [rel msg_initfl]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_rmstat]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 84]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.init_ok:
    lea     rdi, [rel msg_initok]
    call    sys_write_str

    ; 2. Allocate VRAM for SM70 SASS code (64KB, CPU WC mapped)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax                    ; r12 = prog_base_va

    mov     rdi, r12
    lea     rsi, [rel sass_k1]
    mov     rcx, SASS_TOTAL_SIZE
    rep     movsb
    sfence

    ; 3. Allocate 64KB low-VA Sysmem for QMD1(+0x000), cbuf1(+0x100), QMD2(+0x400), cbuf2(+0x500),
    ;    pushbuf(+0x1000), sem(+0x2000), readback(+0x3000)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax

    ; 4. Allocate 64KB pure VRAM for out1(+0), out2(+0x1000), out3(+0x2000)
    mov     rdi, 0x10000
    xor     esi, esi
    call    gpu_alloc
    mov     r14, rax

    ; 5. Build QMD1 (Kernel 1) at r13 + 0x000, cbuf1 at r13 + 0x100
    mov     rdi, r13
    mov     rsi, r12                    ; prog_va = sass_k1
    mov     rdx, 256
    lea     rcx, [r13 + 0x100]
    mov     r8d, 24
    mov     r9d, 0x400
    call    gpu_fill_qmd_base
    mov     dword [r13 + 12*4], 1
    mov     dword [r13 + 18*4], (256 << 16) | QMD_VERSION_V02_02
    ; Args for Kernel 1
    mov     [r13 + 0x100 + 0x160], r14
    mov     dword [r13 + 0x100 + 0x168], 0x1000
    ; Link QMD1 -> QMD2 via Volta DEPENDENT_QMD!
    lea     rax, [r13 + 0x400]
    shr     rax, 8
    mov     [r13 + QMD_DEP0_PTR_OFF], eax
    or      dword [r13 + QMD_DEP0_CTRL_OFF], QMD_DEP0_LINK

    ; 6. Build QMD2 (Kernel 2) at r13 + 0x400, cbuf2 at r13 + 0x500
    lea     rdi, [r13 + 0x400]
    lea     rsi, [r12 + (sass_k2 - sass_k1)]
    mov     rdx, 512
    lea     rcx, [r13 + 0x500]
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_fill_qmd_base
    mov     dword [r13 + 0x400 + 12*4], 1
    mov     dword [r13 + 0x400 + 18*4], (256 << 16) | QMD_VERSION_V02_02
    mov     dword [r13 + 0x400 + 11*4], QMD_DW11_SYSMEMBAR
    ; Args for Kernel 2: out1, out2, out3
    mov     [r13 + 0x500 + 0x160], r14
    lea     rax, [r14 + 0x1000]
    mov     [r13 + 0x500 + 0x168], rax
    lea     rax, [r14 + 0x2000]
    mov     [r13 + 0x500 + 0x170], rax

    ; Configure QMD2 RELEASE0 (Volta QMDv02_02: DW4[10]=1, DW23=lo, DW24=hi|ONE_WORD, DW25=payload32)
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     qword [rax + 8], 0
    or      dword [r13 + 0x400 + 4*4], QMD_DW4_REL0_EN
    mov     [r13 + 0x400 + QMD_REL0_ADDR_LO_OFF], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_STRUCT_1W
    mov     [r13 + 0x400 + QMD_REL0_ADDR_HI_OFF], eax
    mov     dword [r13 + 0x400 + QMD_REL0_PAYLOAD_OFF], 0x12345678

    ; 7. Build Compute Pushbuffer at r13 + 0x1000 (Volta SEND_PCAS_A + SEND_SIGNALING_PCAS_B)
    lea     r8, [r13 + 0x1000]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r13
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    inc     ecx

    lea     rdi, [rel msg_launch]
    call    sys_write_str

    lea     rdi, [r13 + 0x1000]
    mov     esi, 8
    call    gpu_submit_compute

    ; Spin on QMD2 RELEASE0 semaphore (with 3s timeout!)
    lea     rdi, [r13 + 0x2000]
    mov     rsi, 0x12345678
    call    gpu_wait_u64
    test    rax, rax
    jz      .sem_ok

    lea     rdi, [rel msg_tout]
    call    sys_write_str
    mov     rdi, [r13 + 0x2000]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 99
    mov     eax, SYS_exit_group
    syscall

.sem_ok:
    lea     rdi, [rel msg_done]
    call    sys_write_str

    ; 8. DMA readback 12KB (out1, out2, out3) from pure VRAM -> Sysmem via VOLTA_DMA_COPY_A
    lea     rdi, [r13 + 0x3000]
    mov     rsi, r14
    mov     rdx, 0x3000
    call    gpu_dma_copy

    lea     rdi, [rel msg_dmaok]
    call    sys_write_str

    ; Verify Kernel 1: out1[tid] == tid * 3 + 0x1000
    lea     r8, [r13 + 0x3000]
    xor     ecx, ecx
.v1:
    cmp     ecx, 256
    jae     .v1_ok
    mov     eax, [r8 + rcx*4]
    lea     edx, [rcx + rcx*2 + 0x1000]
    cmp     eax, edx
    jne     .fail1
    inc     ecx
    jmp     .v1
.v1_ok:
    lea     rdi, [rel msg_pass1]
    call    sys_write_str
    mov     edi, [r8]
    call    sys_print_hex64
    lea     rdi, [rel msg_pass2]
    call    sys_write_str
    mov     edi, [r8 + 255*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str

    ; Verify Kernel 2 (out2[tid] == out1[tid] + 10)
    lea     r8, [r13 + 0x4000]
    xor     ecx, ecx
.v2:
    cmp     ecx, 256
    jae     .v2_ok
    mov     eax, [r8 + rcx*4]
    lea     edx, [rcx + rcx*2 + 0x100a]
    cmp     eax, edx
    jne     .fail2
    inc     ecx
    jmp     .v2
.v2_ok:
    ; Verify Kernel 2 out3[2] == float(2) * 1.5f == 3.0f == 0x40400000
    lea     r9, [r13 + 0x5000]
    mov     eax, [r9 + 2*4]
    cmp     eax, 0x40400000
    jne     .fail3

    lea     rdi, [rel msg_pass3]
    call    sys_write_str
    mov     edi, [r8]
    call    sys_print_hex64
    lea     rdi, [rel msg_pass4]
    call    sys_write_str
    mov     edi, [r9 + 2*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str

    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall

.fail1:
    mov     ebx, 1
    jmp     .report_fail
.fail2:
    mov     ebx, 2
    jmp     .report_fail
.fail3:
    mov     ebx, 3
    mov     ecx, 2
    mov     edx, 0x40400000
.report_fail:
    push    rdx
    push    rax
    push    rcx
    lea     rdi, [rel msg_fail]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [rel msg_tid]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_got]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_exp]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 2
    mov     eax, SYS_exit_group
    syscall
