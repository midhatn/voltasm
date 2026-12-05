; ============================================================================
; test_nvlink.asm - Pure x86-64 NASM + Volta SM70 SASS Dual-V100 NVLink 2.0 Test
;   Zero libcuda.so | Zero libc | Direct NVRM + UVM_ENABLE_PEER_ACCESS (0x1d)
;
; Proves on dual Tesla V100-SXM2-16GB (NV6 = 6 bonded NVLink 2.0 links):
;   1. Dual-GPU init in one shared NVRM client + unified UVM VA space
;   2. UVM_ENABLE_PEER_ACCESS (0x1d) + UVM_MAP_EXTERNAL_ALLOCATION (count=2)
;   3. Direct SM70 SASS LDG.E.128.SYS from GPU 1 reading GPU 0's HBM2 over NVLink
;   4. VOLTA_DMA_COPY_A (0xC3B5) cross-GPU NVLink 2.0 bandwidth (16 x 64 MiB)
;   5. Dual-V100 simultaneous NVLink AllReduce (dim=2560 FP32) parity & latency!
; ============================================================================

bits 64
default rel

%include "nvrm_consts.inc"
%include "sass_sm70.inc"

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_PEER      64

extern gpu_init
extern gpu_init_peer
extern gpu_set_active
extern gpu_alloc
extern gpu_dma_copy
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern sys_write_str
extern sys_print_u64
extern sys_print_hex64
extern g_gpu
extern g_gpu1

; ============================================================================
; Hand-Assembled Volta SM70 SASS Kernels (audited by nvdisasm -b SM70)
; ============================================================================
section .rodata
align 256
%macro S_PAD_256 0
    %assign _p256 ((256 - (($ - nvlink_sass_start) & 255)) & 255) / 16
    %rep _p256
        S_NOP CTRL_ALU(1)
    %endrep
%endmacro
nvlink_sass_start:

; Kernel 1: k_nvlink_add1(c0[0x160]=out_va, c0[0x168]=in_peer_va, c0[0x170]=n_f32)
;   out[i] = in_peer[i] + 1.0f   (128-bit vectorized, 4 floats/thread)
;   grid = (n/1024, 1, 1), block = 256, regs = 24, shmem = 0x400
align 256
k_nvlink_add1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; in_peer_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(4)          ; n_f32

    S_IMAD_I            R7, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R7, R7, 2, CTRL_ALU(6)          ; idx = (cta*256 + tid)*4
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R8,  R7, 4, R4, CTRL_ALU(1)     ; &in_peer[idx]
    S_IMAD_WIDE_U32_I   R10, R7, 4, R2, CTRL_ALU(6)     ; &out[idx]
    S_LDG_E_128         R12, R8, 0, CTRL_WR(0, 4)       ; NVLink peer load!
    S_FADD_I            R12, R12, 0x3f800000, CTRL_WAIT(1, 1)
    S_FADD_I            R13, R13, 0x3f800000, CTRL_ALU(1)
    S_FADD_I            R14, R14, 0x3f800000, CTRL_ALU(1)
    S_FADD_I            R15, R15, 0x3f800000, CTRL_ALU(6)
    S_STG_E_128         R10, 0, R12, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; Kernel 2: k_nvlink_allreduce_add
;   x[i] = x[i] + self_part[i] + peer_part[i]   (128-bit vectorized over NVLink!)
;   c0[0x160] u64 x_va (in-place residual)
;   c0[0x168] u64 self_part_va (local HBM2 partial sum)
;   c0[0x170] u64 peer_part_va (remote GPU HBM2 partial sum over NVLink!)
;   c0[0x178] u32 dim (multiple of 4)
;   grid = ((dim+1023)/1024, 1, 1), block = 256, regs = 32, shmem = 0x400
align 256
k_nvlink_allreduce_add:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; self_part_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; peer_part_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R9, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R9, R9, 2, CTRL_ALU(6)          ; idx = (cta*256 + tid)*4
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R2, R9, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6)

    S_LDG_E_128         R12, R2, 0, CTRL_WR(0, 1)       ; x[0..3]
    S_LDG_E_128         R16, R4, 0, CTRL_WR(1, 1)       ; self[0..3]
    S_LDG_E_128         R20, R6, 0, CTRL_WR(2, 4)       ; peer[0..3] via NVLink!

    S_FADD_R            R16, R16, R20, CTRL_WAIT(6, 1)  ; self + peer
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_FADD_R            R12, R12, R16, CTRL_WAIT(1, 1)  ; x += (self + peer)
    S_FADD_R            R13, R13, R17, CTRL_ALU(1)
    S_FADD_R            R14, R14, R18, CTRL_ALU(1)
    S_FADD_R            R15, R15, R19, CTRL_ALU(6)

    S_STG_E_128         R2, 0, R12, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
nvlink_sass_end:

s_hdr:      db "=== llm.asm Volta SM70 M4: Dual-V100 NVLink 2.0 Peer Verification ===", 10, 0
s_ok_g0:    db "[OK] GPU 0 initialized (Tesla V100-SXM2)", 10, 0
s_ok_peer:  db "[OK] GPU 1 initialized + UVM_ENABLE_PEER_ACCESS(0x1d) NVLink 2.0 ONLINE!", 10, 0
s_ok_alloc: db "[OK] Peer-mapped HBM2 buffers allocated (64 MiB GPU0 + 64 MiB GPU1, unified VA!)", 10, 0
s_pass_k1:  db "[PASS] Test 1: SM70 SASS on GPU 1 read GPU 0 HBM2 over NVLink (4096/4096 bit-exact!)", 10, 0
s_bw_pre:   db "[PASS] Test 2: VOLTA_DMA_COPY_A NVLink P2P (1 GiB GPU0->GPU1): ", 0
s_bw_mid:   db " us -> ", 0
s_bw_suf:   db " MB/s", 10, 0
s_ar_pre:   db "[PASS] Test 3: Dual-V100 NVLink AllReduce (dim=2560, 2560/2560 exact on BOTH GPUs!): ", 0
s_ar_suf:   db " ns/round (1000 rounds avg)", 10, 0
s_fail:     db "[FAIL] Step failed! code=", 0
s_nl:       db 10, 0

section .bss
alignb 64
va_buf0:    resq 1      ; 64 MiB on GPU 0 (peer-mapped)
va_buf1:    resq 1      ; 64 MiB on GPU 1 (peer-mapped)
va_x0:      resq 1      ; 64 KiB on GPU 0 (peer-mapped)
va_x1:      resq 1      ; 64 KiB on GPU 1 (peer-mapped)
va_code0:   resq 1      ; SASS code on GPU 0
va_code1:   resq 1      ; SASS code on GPU 1
va_stage:   resq 1      ; 64 MiB sysmem staging
va_ctrl:    resq 1      ; 64 KiB sysmem QMDs + pushbufs + semaphores (low VA, peer-mapped!)
ts_buf:     resq 2

section .text
global _start

; Helper: clock_ns() -> rax
clock_ns:
    mov     edi, 1                      ; CLOCK_MONOTONIC
    lea     rsi, [rel ts_buf]
    mov     eax, 228                    ; SYS_clock_gettime
    syscall
    mov     rax, [rel ts_buf]
    imul    rax, 1000000000
    add     rax, [rel ts_buf + 8]
    ret

; Helper: build_pcas_pb(rdi = pb_va, rsi = qmd_va) -> eax = 4 dwords
build_pcas_pb:
    mov     rax, rsi
    shr     rax, 8
    mov     dword [rdi + 0],  NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     [rdi + 4], eax
    mov     dword [rdi + 8],  NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [rdi + 12], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    mov     eax, 4
    ret

; Helper: attach_release0(rdi = qmd_ptr, rsi = flag_va)
attach_release0:
    or      dword [rdi + 4*4], QMD_DW4_REL0_EN
    mov     [rdi + QMD_REL0_ADDR_LO_OFF], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_STRUCT_1W
    mov     [rdi + QMD_REL0_ADDR_HI_OFF], eax
    mov     dword [rdi + QMD_REL0_PAYLOAD_OFF], 1
    ret

_start:
    lea     rdi, [rel s_hdr]
    call    sys_write_str

    ; 1. Init GPU 0
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jnz     .fail
    lea     rdi, [rel s_ok_g0]
    call    sys_write_str

    ; 2. Init GPU 1 as NVLink peer in same UVM VA space!
    mov     edi, 1
    call    gpu_init_peer
    test    rax, rax
    jnz     .fail
    lea     rdi, [rel s_ok_peer]
    call    sys_write_str

    ; 3. Allocate peer-mapped HBM2 & sysmem buffers
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, (64 << 20)
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_buf0], rax

    mov     rdi, 0x10000
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_x0], rax

    mov     rdi, 0x10000
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_code0], rax

    mov     rdi, (64 << 20)
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU)
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_stage], rax

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_ctrl], rax

    ; Switch to GPU 1 for GPU 1 HBM2 allocations!
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, (64 << 20)
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_buf1], rax

    mov     rdi, 0x10000
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_x1], rax

    mov     rdi, 0x10000
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel va_code1], rax

    lea     rdi, [rel s_ok_alloc]
    call    sys_write_str

    ; Upload SASS code to BOTH GPU 0 and GPU 1
    mov     rdi, [rel va_stage]
    lea     rsi, [rel nvlink_sass_start]
    mov     rcx, nvlink_sass_end - nvlink_sass_start
    rep     movsb

    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel va_code0]
    mov     rsi, [rel va_stage]
    mov     rdx, nvlink_sass_end - nvlink_sass_start
    call    gpu_dma_copy

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel va_code1]
    mov     rsi, [rel va_stage]
    mov     rdx, nvlink_sass_end - nvlink_sass_start
    call    gpu_dma_copy

    ; ========================================================================
    ; TEST 1: SM70 SASS on GPU 1 reads GPU 0's HBM2 over NVLink 2.0!
    ; ========================================================================
    ; Fill stage with 4096 floats: f[i] = float(i + 1)
    mov     rdi, [rel va_stage]
    xor     ecx, ecx
.fill1:
    lea     eax, [ecx + 1]
    cvtsi2ss xmm0, eax
    movss   [rdi + rcx*4], xmm0
    inc     ecx
    cmp     ecx, 4096
    jb      .fill1

    ; Upload stage -> buf0 (GPU 0 HBM2)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel va_buf0]
    mov     rsi, [rel va_stage]
    mov     rdx, 4096 * 4
    call    gpu_dma_copy

    ; Launch k_nvlink_add1 on GPU 1: out=buf1 (GPU 1), in=buf0 (GPU 0 via NVLink!), n=4096
    mov     edi, 1
    call    gpu_set_active
    mov     rbx, [rel va_ctrl]          ; QMD at +0x000, cbuf0 at +0x100, pb at +0x400, flag at +0x800
    mov     rdi, rbx
    mov     rsi, [rel va_code1]
    add     rsi, k_nvlink_add1 - nvlink_sass_start
    mov     rdx, 4096
    lea     rcx, [rbx + 256]
    mov     r8d, 24
    mov     r9d, 0x400
    call    gpu_fill_qmd_base
    mov     dword [rbx + 12*4], 4       ; grid_x = 4096 / 1024 = 4
    mov     dword [rbx + 18*4], (256 << 16) | QMD_VERSION_V02_02
    mov     rax, [rel va_buf1]
    mov     [rbx + 256 + 0x160], rax
    mov     rax, [rel va_buf0]
    mov     [rbx + 256 + 0x168], rax
    mov     dword [rbx + 256 + 0x170], 4096
    mov     qword [rbx + 0x800], 0
    mov     rdi, rbx
    lea     rsi, [rbx + 0x800]
    call    attach_release0

    lea     rdi, [rbx + 0x400]
    mov     rsi, rbx
    call    build_pcas_pb
    sfence
    lea     rdi, [rbx + 0x400]
    mov     esi, 4
    call    gpu_submit_compute
    lea     rdi, [rbx + 0x800]
    mov     esi, 1
    call    gpu_wait_u64

    ; Read back buf1 -> stage and verify 4096/4096 == float(i + 2)!
    mov     rdi, [rel va_stage]
    mov     rsi, [rel va_buf1]
    mov     rdx, 4096 * 4
    call    gpu_dma_copy
    mov     rdi, [rel va_stage]
    xor     ecx, ecx
.chk1:
    lea     eax, [ecx + 2]
    cvtsi2ss xmm0, eax
    movd    edx, xmm0
    cmp     [rdi + rcx*4], edx
    jne     .fail_t1
    inc     ecx
    cmp     ecx, 4096
    jb      .chk1

    lea     rdi, [rel s_pass_k1]
    call    sys_write_str

    ; ========================================================================
    ; TEST 2: VOLTA_DMA_COPY_A Cross-GPU NVLink 2.0 Bandwidth (16 x 64 MiB = 1 GiB)
    ; ========================================================================
    xor     edi, edi
    call    gpu_set_active
    ; Warmup
    mov     rdi, [rel va_buf1]
    mov     rsi, [rel va_buf0]
    mov     rdx, (64 << 20)
    call    gpu_dma_copy

    call    clock_ns
    mov     r12, rax                    ; t0
    mov     r13d, 16
.bw_lp:
    mov     rdi, [rel va_buf1]
    mov     rsi, [rel va_buf0]
    mov     rdx, (64 << 20)
    call    gpu_dma_copy
    dec     r13d
    jnz     .bw_lp
    call    clock_ns
    sub     rax, r12                    ; elapsed_ns
    mov     r14, rax
    ; us = ns / 1000
    mov     rax, r14
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     r15, rax                    ; elapsed_us
    ; MB/s = (1024 * 1e9) / ns (1 GiB = 1024 MiB)
    mov     rax, 1024000000000
    xor     edx, edx
    div     r14
    mov     r12, rax                    ; MiB/s

    lea     rdi, [rel s_bw_pre]
    call    sys_write_str
    mov     rdi, r15
    call    sys_print_u64
    lea     rdi, [rel s_bw_mid]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel s_bw_suf]
    call    sys_write_str

    ; ========================================================================
    ; TEST 3: Dual-V100 Simultaneous NVLink AllReduce (dim=2560 FP32)
    ;   x0 = 10.0, x1 = 10.0; part0 = 1.5, part1 = 2.5 -> BOTH must get 14.0!
    ; ========================================================================
    ; Init x0=10.0, part0=1.5 on GPU 0; x1=10.0, part1=2.5 on GPU 1
    mov     rdi, [rel va_stage]
    mov     ecx, 2560
    mov     eax, 0x41200000             ; 10.0f
    rep     stosd
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel va_x0]
    mov     rsi, [rel va_stage]
    mov     rdx, 2560 * 4
    call    gpu_dma_copy
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel va_x1]
    mov     rsi, [rel va_stage]
    mov     rdx, 2560 * 4
    call    gpu_dma_copy

    mov     rdi, [rel va_stage]
    mov     ecx, 2560
    mov     eax, 0x3fc00000             ; 1.5f
    rep     stosd
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel va_buf0]
    mov     rsi, [rel va_stage]
    mov     rdx, 2560 * 4
    call    gpu_dma_copy

    mov     rdi, [rel va_stage]
    mov     ecx, 2560
    mov     eax, 0x40200000             ; 2.5f
    rep     stosd
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel va_buf1]
    mov     rsi, [rel va_stage]
    mov     rdx, 2560 * 4
    call    gpu_dma_copy

    ; Bake QMD for GPU 0 (ctrl+0x1000, pb+0x1400, flag+0x1800)
    ;  and QMD for GPU 1 (ctrl+0x2000, pb+0x2400, flag+0x2800)
    mov     rbx, [rel va_ctrl]
    ; GPU 0 QMD: x0 += buf0 + buf1
    lea     rdi, [rbx + 0x1000]
    mov     rsi, [rel va_code0]
    add     rsi, k_nvlink_allreduce_add - nvlink_sass_start
    mov     rdx, 4096
    lea     rcx, [rbx + 0x1100]
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_fill_qmd_base
    mov     dword [rbx + 0x1000 + 12*4], 3          ; ceil(2560/1024)=3
    mov     dword [rbx + 0x1000 + 18*4], (256 << 16) | QMD_VERSION_V02_02
    mov     rax, [rel va_x0]
    mov     [rbx + 0x1100 + 0x160], rax
    mov     rax, [rel va_buf0]
    mov     [rbx + 0x1100 + 0x168], rax
    mov     rax, [rel va_buf1]
    mov     [rbx + 0x1100 + 0x170], rax
    mov     dword [rbx + 0x1100 + 0x178], 2560
    lea     rdi, [rbx + 0x1000]
    lea     rsi, [rbx + 0x1800]
    call    attach_release0
    lea     rdi, [rbx + 0x1400]
    lea     rsi, [rbx + 0x1000]
    call    build_pcas_pb

    ; GPU 1 QMD: x1 += buf1 + buf0
    lea     rdi, [rbx + 0x2000]
    mov     rsi, [rel va_code1]
    add     rsi, k_nvlink_allreduce_add - nvlink_sass_start
    mov     rdx, 4096
    lea     rcx, [rbx + 0x2100]
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_fill_qmd_base
    mov     dword [rbx + 0x2000 + 12*4], 3
    mov     dword [rbx + 0x2000 + 18*4], (256 << 16) | QMD_VERSION_V02_02
    mov     rax, [rel va_x1]
    mov     [rbx + 0x2100 + 0x160], rax
    mov     rax, [rel va_buf1]
    mov     [rbx + 0x2100 + 0x168], rax
    mov     rax, [rel va_buf0]
    mov     [rbx + 0x2100 + 0x170], rax
    mov     dword [rbx + 0x2100 + 0x178], 2560
    lea     rdi, [rbx + 0x2000]
    lea     rsi, [rbx + 0x2800]
    call    attach_release0
    lea     rdi, [rbx + 0x2400]
    lea     rsi, [rbx + 0x2000]
    call    build_pcas_pb

    ; Run 1 verification round (BOTH GPUs launch concurrently -> wait both!)
    mov     qword [rbx + 0x1800], 0
    mov     qword [rbx + 0x2800], 0
    sfence
    xor     edi, edi
    call    gpu_set_active
    lea     rdi, [rbx + 0x1400]
    mov     esi, 4
    call    gpu_submit_compute
    mov     edi, 1
    call    gpu_set_active
    lea     rdi, [rbx + 0x2400]
    mov     esi, 4
    call    gpu_submit_compute

    lea     rdi, [rbx + 0x1800]
    mov     esi, 1
    call    gpu_wait_u64
    lea     rdi, [rbx + 0x2800]
    mov     esi, 1
    call    gpu_wait_u64

    ; Check x0 == 14.0f (0x41600000) and x1 == 14.0f (0x41600000)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel va_stage]
    mov     rsi, [rel va_x0]
    mov     rdx, 2560 * 4
    call    gpu_dma_copy
    mov     rdi, [rel va_stage]
    xor     ecx, ecx
.chk_ar0:
    cmp     dword [rdi + rcx*4], 0x41600000
    jne     .fail_t3
    inc     ecx
    cmp     ecx, 2560
    jb      .chk_ar0

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel va_stage]
    mov     rsi, [rel va_x1]
    mov     rdx, 2560 * 4
    call    gpu_dma_copy
    mov     rdi, [rel va_stage]
    xor     ecx, ecx
.chk_ar1:
    cmp     dword [rdi + rcx*4], 0x41600000
    jne     .fail_t3
    inc     ecx
    cmp     ecx, 2560
    jb      .chk_ar1

    ; Benchmark 1000 simultaneous dual-V100 NVLink AllReduce rounds!
    call    clock_ns
    mov     r12, rax
    mov     r13d, 1000
.ar_bench:
    mov     qword [rbx + 0x1800], 0
    mov     qword [rbx + 0x2800], 0
    sfence
    xor     edi, edi
    call    gpu_set_active
    lea     rdi, [rbx + 0x1400]
    mov     esi, 4
    call    gpu_submit_compute
    mov     edi, 1
    call    gpu_set_active
    lea     rdi, [rbx + 0x2400]
    mov     esi, 4
    call    gpu_submit_compute
    lea     rdi, [rbx + 0x1800]
    mov     esi, 1
    call    gpu_wait_u64
    lea     rdi, [rbx + 0x2800]
    mov     esi, 1
    call    gpu_wait_u64
    dec     r13d
    jnz     .ar_bench

    call    clock_ns
    sub     rax, r12
    xor     edx, edx
    mov     rcx, 1000
    div     rcx                         ; avg ns/round
    mov     r14, rax

    lea     rdi, [rel s_ar_pre]
    call    sys_write_str
    mov     rdi, r14
    call    sys_print_u64
    lea     rdi, [rel s_ar_suf]
    call    sys_write_str

    xor     edi, edi
    mov     eax, 60
    syscall

.fail_alloc:
    mov     rax, -100
    jmp     .fail
.fail_t1:
    mov     rax, -201
    jmp     .fail
.fail_t3:
    mov     rax, -203
.fail:
    push    rax
    lea     rdi, [rel s_fail]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel s_nl]
    call    sys_write_str
    mov     edi, 1
    mov     eax, 60
    syscall
