; SPDX-License-Identifier: MIT
; ============================================================================
; hw_sdc_runtime.inc - Pure x86-64 NASM Hardware Thermal-Soak & Silent Data
;   Corruption (SDC) Diagnostic Runtime for voltasm (--check-hw / --bench-sdc)
;
; Zero CUDA. Zero nvcc. Zero libc. Zero -m <model> required.
; Validates HBM2 (full-BW evict-first sweeps), bidirectional NVLink 2.0 P2P
; (when TP=2), and HMMA.884.F32.F32 Tensor Cores under sustained thermal load,
; gated by a mandatory fail-closed 1-bit (bit-52) fault-injection self-test.
; ============================================================================

%define HW_SDC_DEF_SEC          60
%define HW_SDC_MAX_SEC          86400
%define HW_SDC_DEF_GB           12
%define HW_SDC_MAX_GB           14

%define HW_SDC_PROG_SZ          0x10000         ; 64 KiB VRAM for 3 SASS kernels
%define HW_SDC_META_SZ          0x10000         ; 64 KiB VRAM per rank (err/golden/hmma_out)
%define HW_SDC_CTRL_SZ          0x20000         ; 128 KiB shared low-VA sysmem (QMDs+staging)

%define HW_SDC_CTRL_STRIDE      0x4000          ; per-rank QMD+cbuf0+pb+sem block
%define HW_SDC_QMD_OFF          0x0000
%define HW_SDC_CBUF_OFF         0x0100
%define HW_SDC_PB_OFF           0x0400
%define HW_SDC_SEM_OFF          0x0800
%define HW_SDC_STAGE_OFF        0x10000         ; 64 KiB host/DMA staging inside va_ctrl

%define HW_SDC_META_ERR_OFF     0x0000          ; 64 B local VRAM error struct
%define HW_SDC_META_GOLD_OFF    0x0100          ; 64 B local VRAM HMMA golden u64
%define HW_SDC_META_OUT_OFF     0x1000          ; grid_x * 8 B local VRAM HMMA digests

%define HW_SDC_HBM_GRID         2048
%define HW_SDC_HBM_BLK          256
%define HW_SDC_HBM_STRIDE       (HW_SDC_HBM_GRID * HW_SDC_HBM_BLK)
%define HW_SDC_FILL_REGS        40              ; R0..R35 + >=2 GV100 reserved regs
%define HW_SDC_VER_REGS         48              ; R0..R42 + >=2 GV100 reserved regs
%define HW_SDC_HMMA_GRID        640
%define HW_SDC_HMMA_BLK         128
%define HW_SDC_HMMA_REGS        72              ; R0..R63 + 2 GV100 reserved regs (>=66 -> 72)
%define HW_SDC_HMMA_ITERS       40000           ; ~1.68 TFLOPs/wave (~21 ms on V100)
%define HW_SDC_HMMA_SEED        0x53444337      ; "SDC7"
%define HW_SDC_HMMA_BURST       4               ; concurrent HMMA waves per soak cycle
%define HW_SDC_HBM_SWEEPS       4               ; concurrent HBM2 sweeps per soak cycle
%define HW_SDC_NVL_CHUNK        (2 << 30)       ; 2 GiB per bidirectional NVLink P2P launch

%define HW_SDC_BIT52_MASK       0x0010000000000000
%define HW_SDC_SEED0_INIT       0x564f4c5441534d30 ; "VOLTASM0"
%define HW_SDC_SEED1_INIT       0x564f4c5441534d31 ; "VOLTASM1"
%define HW_SDC_SEED_STEP        0x9e3779b97f4a7c15
%define HW_SDC_LOG_NS           5000000000      ; 5 s periodic progress line
%define HW_SDC_REFILL_NS        15000000000     ; 15 s thermal HBM2 re-seed/re-fill

%define HW_SDC_SUBSYS_HBM2      0
%define HW_SDC_SUBSYS_NVLINK    1
%define HW_SDC_SUBSYS_HMMA      2

extern sys_munmap
extern k_sdc_hbm_fill_sm70, k_sdc_hbm_verify_sm70, k_sdc_hmma_soak_sm70, hw_sdc_sass_end

global hw_sdc_run_cli
global g_check_hw_enabled, g_check_hw_sec, g_check_hw_gb, g_check_hw_gb_explicit

section .bss
alignb 64
g_check_hw_enabled:     resd 1
g_check_hw_sec:         resd 1
g_check_hw_gb:          resd 1
g_check_hw_gb_explicit: resd 1

hw_n_ranks:             resd 1
hw_nvlink_ok:           resd 1
hw_dev_ids:             resd 2
hw_buf_bytes:           resq 1
hw_n_u64:               resq 1
hw_va_ctrl:             resq 1
hw_hmem_ctrl:           resd 1
hw_pad0:                resd 1
hw_va_prog:             resq 2
hw_hmem_prog:           resd 2
hw_va_meta:             resq 2
hw_hmem_meta:           resd 2
hw_va_buf:              resq 2
hw_hmem_buf:            resd 2
hw_seeds:               resq 2
hw_golden_hmma:         resq 1
hw_gpu_bytes:           resq 2
hw_nvl_bytes:           resq 1
hw_hmma_waves:          resq 1
hw_nvl_chunk_off:       resq 1
hw_t_start_ns:          resq 1
hw_t_last_log_ns:       resq 1
hw_t_last_refill_ns:    resq 1
hw_target_ns:           resq 1
hw_err_snap:            resq 5                  ; [0]=err_cnt(u32), [1]=off, [2]=exp, [3]=got, [4]=xor

section .rodata
m_hw_start1:    db "[HW-SDC] Starting pure-ASM SM70 thermal soak (duration=", 0
m_hw_start2:    db "s, target=", 0
m_hw_start3:    db " GiB/GPU, mode=", 0
m_hw_mode_tp2:  db "TP2-NVLink)", 10, 0
m_hw_mode_tp1:  db "TP1-GPU", 0
m_hw_rp_nl:     db ")", 10, 0
m_hw_alloc1:    db "[HW-SDC] Allocated ", 0
m_hw_alloc2:    db " GiB/GPU HBM2 (", 0
m_hw_alloc3:    db " MiB, ", 0
m_hw_alloc4:    db " GPU(s))", 10, 0
m_hw_st_ok1:    db "[HW-SDC] Self-test PASS: HBM2 bit-52 fault injection (off=", 0
m_hw_st_ok2:    db ", xor=", 0
m_hw_st_ok3:    db ") & HMMA.884 golden=", 0
m_hw_st_ok4:    db " verified on ", 0
m_hw_st_ok5:    db " GPU(s)", 10, 0

m_hw_prog_t:    db "[HW-SDC] t=", 0
m_hw_prog_g0:   db "s | GPU", 0
m_hw_prog_col:  db ": ", 0
m_hw_prog_gib:  db " GiB (err=0)", 0
m_hw_prog_g1:   db " | GPU1: ", 0
m_hw_prog_nvl:  db " | NVLink: ", 0
m_hw_prog_nskp: db " | NVLink: skipped (TP=1)", 0
m_hw_prog_hm1:  db " | HMMA: ", 0
m_hw_prog_hm2:  db " waves (err=0)", 10, 0

m_hw_pass1:     db "[HW-SDC] PASS (elapsed=", 0
m_hw_pass2:     db "s, buf=", 0
m_hw_pass3:     db " GiB/GPU, GPU", 0
m_hw_pass_eq:   db "=", 0
m_hw_pass_g1:   db " GiB, GPU1=", 0
m_hw_pass_nvl:  db " GiB, NVLink=", 0
m_hw_pass_nskp: db " GiB, NVLink=skipped", 0
m_hw_pass_hm2:  db " GiB, HMMA=", 0
m_hw_pass_hm:   db ", HMMA=", 0
m_hw_pass_end:  db " waves, errors=0)", 10, 0

m_hw_fail_init0: db "[HW-SDC] FAIL: gpu_init failed (err=", 0
m_hw_fail_init1: db "[HW-SDC] FAIL: gpu_init_peer(1) failed (use --single-card for 1 GPU, err=", 0
m_hw_fail_p2p:   db "[HW-SDC] FAIL: NVLink/P2P peer access unavailable in TP=2 mode", 10, 0
m_hw_fail_alloc: db "[HW-SDC] FAIL: GPU VRAM/sysmem allocation failed", 10, 0
m_hw_fail_sass:  db "[HW-SDC] FAIL: SASS kernel image exceeds 64 KiB buffer", 10, 0
m_hw_fail_dma:   db "[HW-SDC] FAIL: GPU DMA copy failed", 10, 0
m_hw_fail_wait:  db "[HW-SDC] FAIL: GPU wait timeout or poisoned state", 10, 0
m_hw_fail_st_h:  db "[HW-SDC] FAIL: HBM2 bit-52 fault-injection self-test failed on GPU", 0
m_hw_fail_st_m:  db "[HW-SDC] FAIL: HMMA.884 calibration or bit-52 self-test failed on GPU", 0
m_hw_fail_st_x:  db "[HW-SDC] FAIL: Cross-GPU HMMA.884 golden mismatch (GPU0 != GPU1)", 10, 0

m_hw_err_pfx:   db "[HW-SDC] FAIL | GPU=", 0
m_hw_err_sub:   db " | subsys=", 0
m_hw_sub_hbm:   db "HBM2", 0
m_hw_sub_nvl:   db "NVLink", 0
m_hw_sub_hmma:  db "HMMA", 0
m_hw_err_cnt:   db " | err_cnt=", 0
m_hw_err_off:   db " | off_u64=", 0
m_hw_err_boff:  db " (byte=", 0
m_hw_err_exp:   db ") | exp=", 0
m_hw_err_got:   db " | got=", 0
m_hw_err_xor:   db " | xor=", 0
m_hw_err_bit:   db " | bit=", 0
m_hw_dir_01:    db " (0->1)", 10, 0
m_hw_dir_10:    db " (1->0)", 10, 0
m_hw_dot:       db ".", 0
m_hw_nl:        db 10, 0

section .text

; ----------------------------------------------------------------------------
; hw_sdc_print_gib_1dp(rdi = bytes)
; Prints bytes as GiB with 1 decimal place (pure integer, zero SSE/AVX!).
; ----------------------------------------------------------------------------
hw_sdc_print_gib_1dp:
    push    rbx
    mov     rax, rdi
    shr     rax, 20                     ; MiB
    imul    rax, rax, 10
    shr     rax, 10                     ; tenths of GiB = (MiB * 10) / 1024
    xor     edx, edx
    mov     rcx, 10
    div     rcx                         ; rax = int_gib, rdx = tenth (0..9)
    mov     rbx, rdx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel m_hw_dot]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_u64
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_zero_err_va(edi = rank) -> rax = 0 OK, -1 err
; Zeroes 64-byte error struct in local VRAM [va_meta[rank] + HW_SDC_META_ERR_OFF].
; ----------------------------------------------------------------------------
hw_sdc_zero_err_va:
    push    rbx
    mov     ebx, edi
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, HW_SDC_STAGE_OFF
    xor     eax, eax
    mov     [rdi + 0],  rax
    mov     [rdi + 8],  rax
    mov     [rdi + 16], rax
    mov     [rdi + 24], rax
    mov     [rdi + 32], rax
    mov     [rdi + 40], rax
    mov     [rdi + 48], rax
    mov     [rdi + 56], rax
    sfence
    mov     edi, ebx
    call    gpu_set_active
    lea     rax, [rel hw_va_meta]
    mov     rdi, [rax + rbx*8]
    add     rdi, HW_SDC_META_ERR_OFF
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    mov     edx, 64
    call    gpu_dma_copy
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_read_err_va(edi = rank) -> eax = err_cnt (or -1 on DMA error)
; Copies 40-byte error struct from local VRAM into hw_err_snap[0..4].
; ----------------------------------------------------------------------------
hw_sdc_read_err_va:
    push    rbx
    mov     ebx, edi
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, HW_SDC_STAGE_OFF
    lea     rax, [rel hw_va_meta]
    mov     rsi, [rax + rbx*8]
    add     rsi, HW_SDC_META_ERR_OFF
    mov     edx, 64
    call    gpu_dma_copy
    test    rax, rax
    js      .re_dma_err
    lfence
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    lea     rdi, [rel hw_err_snap]
    mov     rax, [rsi + 0]
    mov     [rdi + 0], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    mov     rax, [rsi + 16]
    mov     [rdi + 16], rax
    mov     rax, [rsi + 24]
    mov     [rdi + 24], rax
    mov     rax, [rsi + 32]
    mov     [rdi + 32], rax
    mov     eax, dword [rdi + 0]
    pop     rbx
    ret
.re_dma_err:
    mov     rax, -1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_print_fail_detail(edi = rank, esi = subsys_id)
; Prints exact GPU/subsys/err_cnt/off_u64/byte/exp/got/xor/bit-index from hw_err_snap.
; ----------------------------------------------------------------------------
hw_sdc_print_fail_detail:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + ret + 8 = 32B (16B aligned)
    mov     ebx, edi
    mov     r12d, esi

    lea     rdi, [rel m_hw_err_pfx]
    call    sys_write_str
    lea     rax, [rel hw_dev_ids]
    mov     edi, [rax + rbx*4]
    call    sys_print_u64

    lea     rdi, [rel m_hw_err_sub]
    call    sys_write_str
    cmp     r12d, HW_SDC_SUBSYS_HBM2
    jne     .fd_s1
    lea     rdi, [rel m_hw_sub_hbm]
    jmp     .fd_sp
.fd_s1:
    cmp     r12d, HW_SDC_SUBSYS_NVLINK
    jne     .fd_s2
    lea     rdi, [rel m_hw_sub_nvl]
    jmp     .fd_sp
.fd_s2:
    lea     rdi, [rel m_hw_sub_hmma]
.fd_sp:
    call    sys_write_str

    lea     rdi, [rel m_hw_err_cnt]
    call    sys_write_str
    mov     edi, dword [rel hw_err_snap + 0]
    call    sys_print_u64

    lea     rdi, [rel m_hw_err_off]
    call    sys_write_str
    mov     rdi, [rel hw_err_snap + 8]
    call    sys_print_u64

    lea     rdi, [rel m_hw_err_boff]
    call    sys_write_str
    mov     rdi, [rel hw_err_snap + 8]
    shl     rdi, 3
    call    sys_print_u64

    lea     rdi, [rel m_hw_err_exp]
    call    sys_write_str
    mov     rdi, [rel hw_err_snap + 16]
    call    sys_print_hex64

    lea     rdi, [rel m_hw_err_got]
    call    sys_write_str
    mov     rdi, [rel hw_err_snap + 24]
    call    sys_print_hex64

    lea     rdi, [rel m_hw_err_xor]
    call    sys_write_str
    mov     rdi, [rel hw_err_snap + 32]
    call    sys_print_hex64

    lea     rdi, [rel m_hw_err_bit]
    call    sys_write_str
    mov     rax, [rel hw_err_snap + 32]
    xor     r12d, r12d
    test    rax, rax
    jz      .fd_bit_ok
    bsf     r12, rax
.fd_bit_ok:
    mov     rdi, r12
    call    sys_print_u64

    mov     rax, [rel hw_err_snap + 24]
    bt      rax, r12
    jc      .fd_d01
    lea     rdi, [rel m_hw_dir_10]
    jmp     .fd_dp
.fd_d01:
    lea     rdi, [rel m_hw_dir_01]
.fd_dp:
    call    sys_write_str
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_prep_qmd(edi = rank, rsi = kern_sym, edx = grid_x, ecx = block_x,
;                 r8d = regs, r9d = smem) -> rax = cbuf0_ptr
; Builds QMDv02_02 (uniform 0x11 carveout, SYSMEMBAR, L1+CBUF0 inv, RELEASE0)
; and 4-dword PCAS pushbuffer in va_ctrl + rank * HW_SDC_CTRL_STRIDE.
; ----------------------------------------------------------------------------
hw_sdc_prep_qmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi                   ; rank
    mov     r13d, edx                   ; grid_x
    mov     r14d, ecx                   ; block_x

    mov     rbx, [rel hw_va_ctrl]
    mov     eax, r12d
    imul    rax, rax, HW_SDC_CTRL_STRIDE
    add     rbx, rax                    ; rbx = qmd_ptr (also ctrl_base)
    lea     r15, [rbx + HW_SDC_CBUF_OFF]

    ; prog_va = hw_va_prog[rank] + (kern_sym - k_sdc_hbm_fill_sm70)
    lea     rax, [rel k_sdc_hbm_fill_sm70]
    sub     rsi, rax
    lea     rax, [rel hw_va_prog]
    add     rsi, [rax + r12*8]

    mov     rdi, rbx
    mov     rdx, 4096
    mov     rcx, r15
    ; r8d = regs, r9d = smem already in place
    call    gpu_fill_qmd_base

    ; Uniform 0x11 SMEM/L1 carveout (64 KiB SMEM / 64 KiB L1)
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax

    ; Invalidate both L1 data cache and constant cache on every launch
    mov     dword [rbx + 5*4], (QMD_DW5_INVALIDATE | QMD_DW5_INV_CONST)
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    ; Grid & Block dims
    mov     [rbx + 12*4], r13d
    mov     eax, r14d
    shl     eax, 16
    or      eax, QMD_VERSION_V02_02
    mov     [rbx + 18*4], eax

    ; Attach RELEASE0 1-word semaphore at ctrl_base + HW_SDC_SEM_OFF (payload=1)
    lea     rcx, [rbx + HW_SDC_SEM_OFF]
    mov     qword [rcx], 0
    or      dword [rbx + 4*4], QMD_DW4_REL0_EN
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    mov     rax, rcx
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_STRUCT_1W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], eax
    mov     dword [rbx + QMD_REL0_PAYLOAD_OFF], 1

    ; Build 4-dword PCAS pushbuffer at ctrl_base + HW_SDC_PB_OFF
    lea     rdi, [rbx + HW_SDC_PB_OFF]
    mov     rax, rbx
    shr     rax, 8
    mov     dword [rdi + 0],  NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     [rdi + 4], eax
    mov     dword [rdi + 8],  NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [rdi + 12], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    ; Zero cbuf0[0x160..0x1bf] (12 qwords)
    xor     eax, eax
    mov     ecx, 12
    lea     rdi, [r15 + 0x160]
.pq_z:
    mov     [rdi], rax
    add     rdi, 8
    dec     ecx
    jnz     .pq_z

    mov     rax, r15
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_submit_and_wait_active() -> rax = 0 OK, -1 timeout/poisoned
; Submits prepared QMDs on all active ranks concurrently, then waits on all.
; ----------------------------------------------------------------------------
hw_sdc_submit_and_wait_active:
    push    rbx
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, HW_SDC_PB_OFF
    mov     esi, 4
    call    gpu_submit_compute

    cmp     dword [rel hw_n_ranks], 2
    jb      .sw_w0
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, (HW_SDC_CTRL_STRIDE + HW_SDC_PB_OFF)
    mov     esi, 4
    call    gpu_submit_compute

.sw_w0:
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, HW_SDC_SEM_OFF
    mov     esi, 1
    call    gpu_wait_u64
    test    rax, rax
    js      .sw_fail

    cmp     dword [rel hw_n_ranks], 2
    jb      .sw_ok
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, (HW_SDC_CTRL_STRIDE + HW_SDC_SEM_OFF)
    mov     esi, 1
    call    gpu_wait_u64
    test    rax, rax
    js      .sw_fail

.sw_ok:
    xor     eax, eax
    pop     rbx
    ret
.sw_fail:
    lea     rdi, [rel m_hw_fail_wait]
    call    sys_write_str
    mov     rax, -1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_submit_and_wait_one(edi = rank) -> rax = 0 OK, -1 timeout/poisoned
; ----------------------------------------------------------------------------
hw_sdc_submit_and_wait_one:
    push    rbx
    mov     ebx, edi
    sfence
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, [rel hw_va_ctrl]
    mov     eax, ebx
    imul    rax, rax, HW_SDC_CTRL_STRIDE
    add     rdi, rax
    add     rdi, HW_SDC_PB_OFF
    mov     esi, 4
    call    gpu_submit_compute

    mov     rdi, [rel hw_va_ctrl]
    mov     eax, ebx
    imul    rax, rax, HW_SDC_CTRL_STRIDE
    add     rdi, rax
    add     rdi, HW_SDC_SEM_OFF
    mov     esi, 1
    call    gpu_wait_u64
    test    rax, rax
    js      .swo_fail
    xor     eax, eax
    pop     rbx
    ret
.swo_fail:
    lea     rdi, [rel m_hw_fail_wait]
    call    sys_write_str
    mov     rax, -1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_launch_fill_all() -> rax = 0 OK, -1 err
; Fills entire HBM2 buffer on all active ranks concurrently with hw_seeds[r].
; ----------------------------------------------------------------------------
hw_sdc_launch_fill_all:
    push    rbx
    xor     ebx, ebx
.fl_lp:
    cmp     ebx, [rel hw_n_ranks]
    jae     .fl_go
    mov     edi, ebx
    lea     rsi, [rel k_sdc_hbm_fill_sm70]
    mov     edx, HW_SDC_HBM_GRID
    mov     ecx, HW_SDC_HBM_BLK
    mov     r8d, HW_SDC_FILL_REGS
    mov     r9d, 0x400
    call    hw_sdc_prep_qmd
    lea     rcx, [rel hw_va_buf]
    mov     rdx, [rcx + rbx*8]
    mov     [rax + 0x160], rdx          ; dst_va
    mov     rdx, [rel hw_n_u64]
    mov     [rax + 0x168], rdx          ; n_u64
    lea     rcx, [rel hw_seeds]
    mov     rdx, [rcx + rbx*8]
    mov     [rax + 0x170], rdx          ; seed_u64
    mov     qword [rax + 0x178], 0      ; base_idx_u64 = 0
    mov     dword [rax + 0x180], HW_SDC_HBM_STRIDE
    inc     ebx
    jmp     .fl_lp
.fl_go:
    call    hw_sdc_submit_and_wait_active
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_print_progress(rdi = elapsed_sec)
; ----------------------------------------------------------------------------
hw_sdc_print_progress:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rel m_hw_prog_t]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_u64
    lea     rdi, [rel m_hw_prog_g0]
    call    sys_write_str
    mov     edi, [rel hw_dev_ids + 0]
    call    sys_print_u64
    lea     rdi, [rel m_hw_prog_col]
    call    sys_write_str
    mov     rdi, [rel hw_gpu_bytes + 0]
    call    hw_sdc_print_gib_1dp
    lea     rdi, [rel m_hw_prog_gib]
    call    sys_write_str

    cmp     dword [rel hw_n_ranks], 2
    jb      .pp_tp1
    lea     rdi, [rel m_hw_prog_g1]
    call    sys_write_str
    mov     rdi, [rel hw_gpu_bytes + 8]
    call    hw_sdc_print_gib_1dp
    lea     rdi, [rel m_hw_prog_gib]
    call    sys_write_str
    lea     rdi, [rel m_hw_prog_nvl]
    call    sys_write_str
    mov     rdi, [rel hw_nvl_bytes]
    call    hw_sdc_print_gib_1dp
    lea     rdi, [rel m_hw_prog_gib]
    call    sys_write_str
    jmp     .pp_hm
.pp_tp1:
    lea     rdi, [rel m_hw_prog_nskp]
    call    sys_write_str
.pp_hm:
    lea     rdi, [rel m_hw_prog_hm1]
    call    sys_write_str
    mov     rdi, [rel hw_hmma_waves]
    call    sys_print_u64
    lea     rdi, [rel m_hw_prog_hm2]
    call    sys_write_str
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_cleanup()
; Frees all allocated GPU VRAM / UVM / sysmem resources cleanly.
; ----------------------------------------------------------------------------
hw_sdc_cleanup:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + ret + 8 = 32B (16B aligned)
    xor     ebx, ebx
.cl_lp:
    cmp     ebx, 2
    jae     .cl_ctrl

    ; Free main HBM2 buffer
    lea     rax, [rel hw_va_buf]
    mov     r12, [rax + rbx*8]
    test    r12, r12
    jz      .cl_meta
    mov     qword [rax + rbx*8], 0
    mov     edi, ebx
    call    gpu_set_active
    lea     rax, [rel hw_hmem_buf]
    mov     edx, [rax + rbx*4]
    mov     dword [rax + rbx*4], 0
    mov     rdi, r12
    mov     rsi, [rel hw_buf_bytes]
    call    gpu_free

.cl_meta:
    lea     rax, [rel hw_va_meta]
    mov     r12, [rax + rbx*8]
    test    r12, r12
    jz      .cl_prog
    mov     qword [rax + rbx*8], 0
    mov     edi, ebx
    call    gpu_set_active
    lea     rax, [rel hw_hmem_meta]
    mov     edx, [rax + rbx*4]
    mov     dword [rax + rbx*4], 0
    mov     rdi, r12
    mov     rsi, HW_SDC_META_SZ
    call    gpu_free

.cl_prog:
    lea     rax, [rel hw_va_prog]
    mov     r12, [rax + rbx*8]
    test    r12, r12
    jz      .cl_nxt
    mov     qword [rax + rbx*8], 0
    mov     edi, ebx
    call    gpu_set_active
    lea     rax, [rel hw_hmem_prog]
    mov     edx, [rax + rbx*4]
    mov     dword [rax + rbx*4], 0
    mov     rdi, r12
    mov     rsi, HW_SDC_PROG_SZ
    call    gpu_free

.cl_nxt:
    inc     ebx
    jmp     .cl_lp

.cl_ctrl:
    mov     r12, [rel hw_va_ctrl]
    test    r12, r12
    jz      .cl_done
    mov     qword [rel hw_va_ctrl], 0
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, r12
    mov     rsi, HW_SDC_CTRL_SZ
    call    sys_munmap
    mov     edx, [rel hw_hmem_ctrl]
    mov     dword [rel hw_hmem_ctrl], 0
    mov     rdi, r12
    mov     rsi, HW_SDC_CTRL_SZ
    call    gpu_free
.cl_done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hw_sdc_run_cli() -> rax = 0 PASS, -1 FAIL
; Full standalone entry point invoked directly from main.asm (zero model!).
; ----------------------------------------------------------------------------
hw_sdc_run_cli:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes + ret + 40 = 96B (16B aligned)

    ; Reset all state
    mov     dword [rel hw_n_ranks], 0
    mov     dword [rel hw_nvlink_ok], 0
    mov     qword [rel hw_buf_bytes], 0
    mov     qword [rel hw_va_ctrl], 0
    mov     dword [rel hw_hmem_ctrl], 0
    mov     qword [rel hw_va_prog + 0], 0
    mov     qword [rel hw_va_prog + 8], 0
    mov     qword [rel hw_hmem_prog], 0
    mov     qword [rel hw_va_meta + 0], 0
    mov     qword [rel hw_va_meta + 8], 0
    mov     qword [rel hw_hmem_meta], 0
    mov     qword [rel hw_va_buf + 0], 0
    mov     qword [rel hw_va_buf + 8], 0
    mov     qword [rel hw_hmem_buf], 0
    mov     qword [rel hw_gpu_bytes + 0], 0
    mov     qword [rel hw_gpu_bytes + 8], 0
    mov     qword [rel hw_nvl_bytes], 0
    mov     qword [rel hw_hmma_waves], 0
    mov     qword [rel hw_nvl_chunk_off], 0
    mov     qword [rel hw_golden_hmma], 0
    mov     rax, HW_SDC_SEED0_INIT
    mov     [rel hw_seeds + 0], rax
    mov     rax, HW_SDC_SEED1_INIT
    mov     [rel hw_seeds + 8], rax

    ; Verify SASS kernel block fits in HW_SDC_PROG_SZ
    lea     rax, [rel hw_sdc_sass_end]
    lea     rcx, [rel k_sdc_hbm_fill_sm70]
    sub     rax, rcx
    cmp     rax, HW_SDC_PROG_SZ
    jbe     .sz_ok
    lea     rdi, [rel m_hw_fail_sass]
    call    sys_write_str
    jmp     .fail
.sz_ok:

    ; Print startup banner
    lea     rdi, [rel m_hw_start1]
    call    sys_write_str
    mov     edi, [rel g_check_hw_sec]
    call    sys_print_u64
    lea     rdi, [rel m_hw_start2]
    call    sys_write_str
    mov     edi, [rel g_check_hw_gb]
    call    sys_print_u64
    lea     rdi, [rel m_hw_start3]
    call    sys_write_str
    cmp     dword [rel g_tp1_mode], 0
    jne     .hdr_tp1
    lea     rdi, [rel m_hw_mode_tp2]
    call    sys_write_str
    jmp     .init_gpus
.hdr_tp1:
    lea     rdi, [rel m_hw_mode_tp1]
    call    sys_write_str
    mov     edi, [rel g_gpu_index]
    call    sys_print_u64
    lea     rdi, [rel m_hw_rp_nl]
    call    sys_write_str

.init_gpus:
    cmp     dword [rel g_tp1_mode], 0
    jne     .init_tp1
    ; Dual-V100 TP=2 + NVLink P2P
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    js      .fail_init0
    mov     edi, 1
    call    gpu_init_peer
    test    rax, rax
    js      .fail_init1
    cmp     dword [rel g_peer_enabled], 0
    jne     .p2p_ok
    lea     rdi, [rel m_hw_fail_p2p]
    call    sys_write_str
    jmp     .fail
.p2p_ok:
    mov     dword [rel hw_n_ranks], 2
    mov     dword [rel hw_nvlink_ok], 1
    mov     dword [rel hw_dev_ids + 0], 0
    mov     dword [rel hw_dev_ids + 4], 1
    jmp     .alloc_res

.init_tp1:
    mov     edi, [rel g_gpu_index]
    call    gpu_init
    test    rax, rax
    js      .fail_init0
    mov     dword [rel hw_n_ranks], 1
    mov     dword [rel hw_nvlink_ok], 0
    mov     eax, [rel g_gpu_index]
    mov     [rel hw_dev_ids + 0], eax
    mov     dword [rel hw_dev_ids + 4], 0
    jmp     .alloc_res

.fail_init0:
    mov     r12, rax
    lea     rdi, [rel m_hw_fail_init0]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_hex64
    lea     rdi, [rel m_hw_rp_nl]
    call    sys_write_str
    jmp     .fail
.fail_init1:
    mov     r12, rax
    lea     rdi, [rel m_hw_fail_init1]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_hex64
    lea     rdi, [rel m_hw_rp_nl]
    call    sys_write_str
    jmp     .fail

.alloc_res:
    ; 1. Shared low-VA CPU-mapped sysmem control + staging buffer (128 KiB)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, HW_SDC_CTRL_SZ
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    mov     [rel hw_va_ctrl], rax
    mov     [rel hw_hmem_ctrl], edx

    ; Copy 3 SM70 SASS kernels into staging once
    mov     rdi, rax
    add     rdi, HW_SDC_STAGE_OFF
    lea     rsi, [rel k_sdc_hbm_fill_sm70]
    lea     rcx, [rel hw_sdc_sass_end]
    sub     rcx, rsi
    mov     r12, rcx                    ; r12 = sass_bytes
    rep     movsb
    sfence

    ; 2. Per-rank prog (64 KiB VRAM) + meta (64 KiB VRAM) + DMA upload SASS
    xor     ebx, ebx
.ar_lp:
    cmp     ebx, [rel hw_n_ranks]
    jae     .alloc_hbm
    mov     edi, ebx
    call    gpu_set_active

    mov     rdi, HW_SDC_PROG_SZ
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    lea     rcx, [rel hw_va_prog]
    mov     [rcx + rbx*8], rax
    lea     rcx, [rel hw_hmem_prog]
    mov     [rcx + rbx*4], edx

    mov     rdi, rax
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    mov     rdx, r12
    call    gpu_dma_copy
    test    rax, rax
    js      .fail_dma

    mov     rdi, HW_SDC_META_SZ
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail_alloc
    lea     rcx, [rel hw_va_meta]
    mov     [rcx + rbx*8], rax
    lea     rcx, [rel hw_hmem_meta]
    mov     [rcx + rbx*4], edx

    inc     ebx
    jmp     .ar_lp

.alloc_hbm:
    ; 3. Allocate symmetric HBM2 buffer with safe auto-clamp & step-down!
    mov     r12d, [rel g_check_hw_gb]
    shl     r12, 30                     ; target bytes = gb << 30
    ; Clamp against min(fb_size) - 2 GiB when fb_size > 2 GiB
    xor     edi, edi
    call    gpu_get_fb_size
    mov     r13, rax
    cmp     dword [rel hw_n_ranks], 2
    jb      .fb_min_ok
    mov     edi, 1
    call    gpu_get_fb_size
    cmp     rax, r13
    cmovb   r13, rax
.fb_min_ok:
    mov     rcx, (2 << 30)
    cmp     r13, rcx
    jbe     .try_alloc_hbm
    sub     r13, rcx
    and     r13, ~((1 << 30) - 1)       ; floor to whole GiB
    cmp     r13, (1 << 30)
    jb      .try_alloc_hbm
    cmp     r12, r13
    cmova   r12, r13

.try_alloc_hbm:
    mov     r14d, GPU_ALLOC_PEER
    cmp     dword [rel hw_n_ranks], 2
    jae     .ta_r0
    xor     r14d, r14d
.ta_r0:
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, r12
    mov     esi, r14d
    call    gpu_alloc
    test    rax, rax
    jz      .step_down_hbm
    mov     [rel hw_va_buf + 0], rax
    mov     [rel hw_hmem_buf + 0], edx

    cmp     dword [rel hw_n_ranks], 2
    jb      .hbm_alloc_ok
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, r12
    mov     esi, r14d
    call    gpu_alloc
    test    rax, rax
    jnz     .ta_r1_ok
    ; Free rank 0 before stepping down so both GPUs stay symmetric
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel hw_va_buf + 0]
    mov     rsi, r12
    mov     edx, [rel hw_hmem_buf + 0]
    mov     qword [rel hw_va_buf + 0], 0
    mov     dword [rel hw_hmem_buf + 0], 0
    call    gpu_free
    jmp     .step_down_hbm
.ta_r1_ok:
    mov     [rel hw_va_buf + 8], rax
    mov     [rel hw_hmem_buf + 4], edx
    jmp     .hbm_alloc_ok

.step_down_hbm:
    mov     rcx, (1 << 30)
    cmp     r12, rcx
    ja      .sd_sub_1g
    cmp     r12, (64 << 20)
    jbe     .fail_alloc
    shr     r12, 1
    jmp     .try_alloc_hbm
.sd_sub_1g:
    sub     r12, rcx
    jmp     .try_alloc_hbm

.hbm_alloc_ok:
    mov     [rel hw_buf_bytes], r12
    mov     rax, r12
    shr     rax, 3
    mov     [rel hw_n_u64], rax

    lea     rdi, [rel m_hw_alloc1]
    call    sys_write_str
    mov     rdi, r12
    call    hw_sdc_print_gib_1dp
    lea     rdi, [rel m_hw_alloc2]
    call    sys_write_str
    mov     rdi, r12
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel m_hw_alloc3]
    call    sys_write_str
    mov     edi, [rel hw_n_ranks]
    call    sys_print_u64
    lea     rdi, [rel m_hw_alloc4]
    call    sys_write_str

    ; ========================================================================
    ; PHASE 1: Initial Fill + Mandatory 1-Bit (Bit-52) Fault-Injection Self-Test
    ; ========================================================================
    call    hw_sdc_launch_fill_all
    test    rax, rax
    js      .fail

    ; Choose test word index near end of buffer (past 4 GiB when buf >= 5 GiB!)
    mov     r13, [rel hw_n_u64]
    sub     r13, 1024                   ; r13 = test_off_u64 (even, 16B aligned)

    xor     ebx, ebx                    ; rank loop
.st_hbm_lp:
    cmp     ebx, [rel hw_n_ranks]
    jae     .st_hmma_cal

    ; 1a. DMA read 8 bytes at buf[rank] + test_off_u64 * 8
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, HW_SDC_STAGE_OFF
    lea     rax, [rel hw_va_buf]
    mov     rsi, [rax + rbx*8]
    lea     rcx, [r13 * 8]
    add     rsi, rcx
    mov     edx, 8
    call    gpu_dma_copy
    test    rax, rax
    js      .fail_dma
    lfence

    ; Save orig word in r14, flip bit 52 (0x0010000000000000), DMA write back 8 bytes!
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    mov     r14, [rsi]                  ; orig_w
    mov     r15, HW_SDC_BIT52_MASK
    mov     rax, r14
    xor     rax, r15
    mov     [rsi], rax
    sfence

    lea     rax, [rel hw_va_buf]
    mov     rdi, [rax + rbx*8]
    lea     rcx, [r13 * 8]
    add     rdi, rcx
    mov     edx, 8
    call    gpu_dma_copy
    test    rax, rax
    js      .fail_dma

    ; Zero err_va[rank] and launch full-buffer k_sdc_hbm_verify_sm70 on rank
    mov     edi, ebx
    call    hw_sdc_zero_err_va
    test    rax, rax
    js      .fail_dma

    mov     edi, ebx
    lea     rsi, [rel k_sdc_hbm_verify_sm70]
    mov     edx, HW_SDC_HBM_GRID
    mov     ecx, HW_SDC_HBM_BLK
    mov     r8d, HW_SDC_VER_REGS
    mov     r9d, 0x400
    call    hw_sdc_prep_qmd
    lea     rcx, [rel hw_va_buf]
    mov     rdx, [rcx + rbx*8]
    mov     [rax + 0x160], rdx          ; src_va
    mov     rdx, [rel hw_n_u64]
    mov     [rax + 0x168], rdx          ; n_u64
    lea     rcx, [rel hw_seeds]
    mov     rdx, [rcx + rbx*8]
    mov     [rax + 0x170], rdx          ; seed_u64
    mov     qword [rax + 0x178], 0      ; base_idx_u64
    mov     dword [rax + 0x180], HW_SDC_HBM_STRIDE
    lea     rcx, [rel hw_va_meta]
    mov     rdx, [rcx + rbx*8]
    add     rdx, HW_SDC_META_ERR_OFF
    mov     [rax + 0x188], rdx          ; err_va

    mov     edi, ebx
    call    hw_sdc_submit_and_wait_one
    test    rax, rax
    js      .fail

    ; Read back err_va[rank] and assert err_cnt==1, off==r13, exp==r14, xor==BIT52
    mov     edi, ebx
    call    hw_sdc_read_err_va
    cmp     eax, 1
    jne     .fail_st_hbm
    cmp     [rel hw_err_snap + 8], r13
    jne     .fail_st_hbm
    cmp     [rel hw_err_snap + 16], r14
    jne     .fail_st_hbm
    mov     rax, r14
    xor     rax, r15
    cmp     [rel hw_err_snap + 24], rax
    jne     .fail_st_hbm
    cmp     [rel hw_err_snap + 32], r15
    jne     .fail_st_hbm

    ; Restore original 8-byte word via DMA (never clobber adjacent word!)
    mov     edi, ebx
    call    gpu_set_active
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    mov     [rsi], r14
    sfence
    lea     rax, [rel hw_va_buf]
    mov     rdi, [rax + rbx*8]
    lea     rcx, [r13 * 8]
    add     rdi, rcx
    mov     edx, 8
    call    gpu_dma_copy
    test    rax, rax
    js      .fail_dma

    inc     ebx
    jmp     .st_hbm_lp

    ; ========================================================================
    ; PHASE 1b: HMMA.884 Golden Calibration + Cross-CTA/Cross-GPU + Bit-52 Self-Test
    ; ========================================================================
.st_hmma_cal:
    xor     ebx, ebx
.hc_prep:
    cmp     ebx, [rel hw_n_ranks]
    jae     .hc_go
    mov     edi, ebx
    lea     rsi, [rel k_sdc_hmma_soak_sm70]
    mov     edx, HW_SDC_HMMA_GRID
    mov     ecx, HW_SDC_HMMA_BLK
    mov     r8d, HW_SDC_HMMA_REGS
    mov     r9d, 0x1000
    call    hw_sdc_prep_qmd
    lea     rcx, [rel hw_va_meta]
    mov     rdx, [rcx + rbx*8]
    lea     r8, [rdx + HW_SDC_META_OUT_OFF]
    mov     [rax + 0x160], r8           ; out_va
    lea     r8, [rdx + HW_SDC_META_GOLD_OFF]
    mov     [rax + 0x168], r8           ; golden_va
    lea     r8, [rdx + HW_SDC_META_ERR_OFF]
    mov     [rax + 0x170], r8           ; err_va
    mov     dword [rax + 0x178], HW_SDC_HMMA_ITERS
    mov     dword [rax + 0x17c], HW_SDC_HMMA_SEED
    mov     dword [rax + 0x180], 0      ; flags = 0 (write-only calibration)
    inc     ebx
    jmp     .hc_prep
.hc_go:
    call    hw_sdc_submit_and_wait_active
    test    rax, rax
    js      .fail

    ; Verify ALL 640 CTAs on each rank agree on exact non-zero golden u64
    ; (and rank 1 == rank 0 in TP=2!)
    xor     ebx, ebx
.hc_chk_lp:
    cmp     ebx, [rel hw_n_ranks]
    jae     .st_hmma_fi
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, [rel hw_va_ctrl]
    add     rdi, HW_SDC_STAGE_OFF
    lea     rax, [rel hw_va_meta]
    mov     rsi, [rax + rbx*8]
    add     rsi, HW_SDC_META_OUT_OFF
    mov     edx, (HW_SDC_HMMA_GRID * 8)
    call    gpu_dma_copy
    test    rax, rax
    js      .fail_dma
    lfence
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    mov     r14, [rsi]                  ; CTA 0 digest
    test    r14, r14
    jz      .fail_st_hmma
    mov     ecx, 1
.hc_cta_lp:
    cmp     ecx, HW_SDC_HMMA_GRID
    jae     .hc_cta_ok
    cmp     [rsi + rcx*8], r14
    jne     .fail_st_hmma
    inc     ecx
    jmp     .hc_cta_lp
.hc_cta_ok:
    test    ebx, ebx
    jnz     .hc_cmp_r0
    mov     [rel hw_golden_hmma], r14
    jmp     .hc_nxt
.hc_cmp_r0:
    cmp     [rel hw_golden_hmma], r14
    je      .hc_nxt
    lea     rdi, [rel m_hw_fail_st_x]
    call    sys_write_str
    jmp     .fail
.hc_nxt:
    inc     ebx
    jmp     .hc_chk_lp

.st_hmma_fi:
    ; 1-bit HMMA fault-injection self-test on every active rank:
    ; Write golden ^ BIT52 -> golden_va, run grid=1 flags=1, assert err_cnt==1 & xor==BIT52,
    ; then restore exact golden -> golden_va!
    xor     ebx, ebx
.hf_lp:
    cmp     ebx, [rel hw_n_ranks]
    jae     .st_all_pass
    mov     edi, ebx
    call    hw_sdc_zero_err_va
    test    rax, rax
    js      .fail_dma

    mov     r14, [rel hw_golden_hmma]
    mov     r15, HW_SDC_BIT52_MASK
    mov     edi, ebx
    call    gpu_set_active
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    mov     rax, r14
    xor     rax, r15
    mov     [rsi], rax
    sfence
    lea     rax, [rel hw_va_meta]
    mov     rdi, [rax + rbx*8]
    add     rdi, HW_SDC_META_GOLD_OFF
    mov     edx, 8
    call    gpu_dma_copy
    test    rax, rax
    js      .fail_dma

    mov     edi, ebx
    lea     rsi, [rel k_sdc_hmma_soak_sm70]
    mov     edx, 1                      ; grid_x = 1
    mov     ecx, HW_SDC_HMMA_BLK
    mov     r8d, HW_SDC_HMMA_REGS
    mov     r9d, 0x1000
    call    hw_sdc_prep_qmd
    lea     rcx, [rel hw_va_meta]
    mov     rdx, [rcx + rbx*8]
    lea     r8, [rdx + HW_SDC_META_OUT_OFF]
    mov     [rax + 0x160], r8
    lea     r8, [rdx + HW_SDC_META_GOLD_OFF]
    mov     [rax + 0x168], r8
    lea     r8, [rdx + HW_SDC_META_ERR_OFF]
    mov     [rax + 0x170], r8
    mov     dword [rax + 0x178], HW_SDC_HMMA_ITERS
    mov     dword [rax + 0x17c], HW_SDC_HMMA_SEED
    mov     dword [rax + 0x180], 1      ; flags = 1 (verify!)

    mov     edi, ebx
    call    hw_sdc_submit_and_wait_one
    test    rax, rax
    js      .fail

    mov     edi, ebx
    call    hw_sdc_read_err_va
    cmp     eax, 1
    jne     .fail_st_hmma
    cmp     [rel hw_err_snap + 32], r15
    jne     .fail_st_hmma

    ; Restore clean golden_hmma into golden_va[rank]
    mov     edi, ebx
    call    gpu_set_active
    mov     rsi, [rel hw_va_ctrl]
    add     rsi, HW_SDC_STAGE_OFF
    mov     [rsi], r14
    sfence
    lea     rax, [rel hw_va_meta]
    mov     rdi, [rax + rbx*8]
    add     rdi, HW_SDC_META_GOLD_OFF
    mov     edx, 8
    call    gpu_dma_copy
    test    rax, rax
    js      .fail_dma

    inc     ebx
    jmp     .hf_lp

.st_all_pass:
    lea     rdi, [rel m_hw_st_ok1]
    call    sys_write_str
    mov     rdi, r13
    call    sys_print_u64
    lea     rdi, [rel m_hw_st_ok2]
    call    sys_write_str
    mov     rdi, HW_SDC_BIT52_MASK
    call    sys_print_hex64
    lea     rdi, [rel m_hw_st_ok3]
    call    sys_write_str
    mov     rdi, [rel hw_golden_hmma]
    call    sys_print_hex64
    lea     rdi, [rel m_hw_st_ok4]
    call    sys_write_str
    mov     edi, [rel hw_n_ranks]
    call    sys_print_u64
    lea     rdi, [rel m_hw_st_ok5]
    call    sys_write_str

    ; ========================================================================
    ; PHASE 2: Sustained Thermal Soak Loop (duration_sec)
    ; ========================================================================
    call    sys_clock_ns
    mov     [rel hw_t_start_ns], rax
    mov     [rel hw_t_last_log_ns], rax
    mov     [rel hw_t_last_refill_ns], rax
    mov     eax, [rel g_check_hw_sec]
    imul    rax, rax, 1000000000
    mov     [rel hw_target_ns], rax

.soak_cycle:
    ; --- (A) Concurrent HMMA.884 Thermal & Determinism Burst (4 waves/cycle) ---
    xor     ebx, ebx
.sk_hm_z:
    cmp     ebx, [rel hw_n_ranks]
    jae     .sk_hm_b
    mov     edi, ebx
    call    hw_sdc_zero_err_va
    test    rax, rax
    js      .fail_dma
    inc     ebx
    jmp     .sk_hm_z

.sk_hm_b:
    mov     r12d, HW_SDC_HMMA_BURST
.sk_hm_wlp:
    xor     ebx, ebx
.sk_hm_p:
    cmp     ebx, [rel hw_n_ranks]
    jae     .sk_hm_go
    mov     edi, ebx
    lea     rsi, [rel k_sdc_hmma_soak_sm70]
    mov     edx, HW_SDC_HMMA_GRID
    mov     ecx, HW_SDC_HMMA_BLK
    mov     r8d, HW_SDC_HMMA_REGS
    mov     r9d, 0x1000
    call    hw_sdc_prep_qmd
    lea     rcx, [rel hw_va_meta]
    mov     rdx, [rcx + rbx*8]
    lea     r8, [rdx + HW_SDC_META_OUT_OFF]
    mov     [rax + 0x160], r8
    lea     r8, [rdx + HW_SDC_META_GOLD_OFF]
    mov     [rax + 0x168], r8
    lea     r8, [rdx + HW_SDC_META_ERR_OFF]
    mov     [rax + 0x170], r8
    mov     dword [rax + 0x178], HW_SDC_HMMA_ITERS
    mov     dword [rax + 0x17c], HW_SDC_HMMA_SEED
    mov     dword [rax + 0x180], 1      ; flags = 1 (verify vs golden!)
    inc     ebx
    jmp     .sk_hm_p
.sk_hm_go:
    call    hw_sdc_submit_and_wait_active
    test    rax, rax
    js      .fail
    inc     qword [rel hw_hmma_waves]
    dec     r12d
    jnz     .sk_hm_wlp

    ; Check HMMA error counters on all active ranks
    xor     ebx, ebx
.sk_hm_chk:
    cmp     ebx, [rel hw_n_ranks]
    jae     .sk_hbm_start
    mov     edi, ebx
    call    hw_sdc_read_err_va
    test    rax, rax
    js      .fail_dma
    jz      .sk_hm_ok
    mov     edi, ebx
    mov     esi, HW_SDC_SUBSYS_HMMA
    call    hw_sdc_print_fail_detail
    jmp     .fail
.sk_hm_ok:
    inc     ebx
    jmp     .sk_hm_chk

    ; --- (B) Concurrent Full-BW Local HBM2 Verify Sweeps (4 sweeps/cycle) ---
.sk_hbm_start:
    xor     ebx, ebx
.sk_hbm_z:
    cmp     ebx, [rel hw_n_ranks]
    jae     .sk_hbm_sw
    mov     edi, ebx
    call    hw_sdc_zero_err_va
    test    rax, rax
    js      .fail_dma
    inc     ebx
    jmp     .sk_hbm_z

.sk_hbm_sw:
    mov     r12d, HW_SDC_HBM_SWEEPS
.sk_hbm_slp:
    xor     ebx, ebx
.sk_hbm_p:
    cmp     ebx, [rel hw_n_ranks]
    jae     .sk_hbm_go
    mov     edi, ebx
    lea     rsi, [rel k_sdc_hbm_verify_sm70]
    mov     edx, HW_SDC_HBM_GRID
    mov     ecx, HW_SDC_HBM_BLK
    mov     r8d, HW_SDC_VER_REGS
    mov     r9d, 0x400
    call    hw_sdc_prep_qmd
    lea     rcx, [rel hw_va_buf]
    mov     rdx, [rcx + rbx*8]
    mov     [rax + 0x160], rdx
    mov     rdx, [rel hw_n_u64]
    mov     [rax + 0x168], rdx
    lea     rcx, [rel hw_seeds]
    mov     rdx, [rcx + rbx*8]
    mov     [rax + 0x170], rdx
    mov     qword [rax + 0x178], 0
    mov     dword [rax + 0x180], HW_SDC_HBM_STRIDE
    lea     rcx, [rel hw_va_meta]
    mov     rdx, [rcx + rbx*8]
    add     rdx, HW_SDC_META_ERR_OFF
    mov     [rax + 0x188], rdx
    inc     ebx
    jmp     .sk_hbm_p
.sk_hbm_go:
    call    hw_sdc_submit_and_wait_active
    test    rax, rax
    js      .fail
    mov     rax, [rel hw_buf_bytes]
    add     [rel hw_gpu_bytes + 0], rax
    cmp     dword [rel hw_n_ranks], 2
    jb      .sk_hbm_nx
    add     [rel hw_gpu_bytes + 8], rax
.sk_hbm_nx:
    dec     r12d
    jnz     .sk_hbm_slp

    xor     ebx, ebx
.sk_hbm_chk:
    cmp     ebx, [rel hw_n_ranks]
    jae     .sk_nvl_start
    mov     edi, ebx
    call    hw_sdc_read_err_va
    test    rax, rax
    js      .fail_dma
    jz      .sk_hbm_ok
    mov     edi, ebx
    mov     esi, HW_SDC_SUBSYS_HBM2
    call    hw_sdc_print_fail_detail
    jmp     .fail
.sk_hbm_ok:
    inc     ebx
    jmp     .sk_hbm_chk

    ; --- (C) Bidirectional NVLink 2.0 P2P Verify Sweep (TP=2 only) ---
.sk_nvl_start:
    cmp     dword [rel hw_nvlink_ok], 0
    je      .sk_post_cycle

    xor     edi, edi
    call    hw_sdc_zero_err_va
    test    rax, rax
    js      .fail_dma
    mov     edi, 1
    call    hw_sdc_zero_err_va
    test    rax, rax
    js      .fail_dma

    ; Compute rotating 2 GiB chunk [chunk_off .. chunk_off + chunk_sz)
    mov     r13, [rel hw_nvl_chunk_off]
    mov     r14, [rel hw_buf_bytes]
    sub     r14, r13                    ; remaining bytes
    mov     rcx, HW_SDC_NVL_CHUNK
    cmp     r14, rcx
    cmova   r14, rcx                    ; r14 = chunk_bytes (multiple of 16)
    mov     r15, r14
    shr     r15, 3                      ; r15 = chunk_n_u64
    mov     rbp, r13
    shr     rbp, 3                      ; rbp = base_idx_u64

    ; GPU 0 verifies GPU 1's buffer over NVLink (src = hw_va_buf[1] + r13, seed1)
    xor     edi, edi
    lea     rsi, [rel k_sdc_hbm_verify_sm70]
    mov     edx, HW_SDC_HBM_GRID
    mov     ecx, HW_SDC_HBM_BLK
    mov     r8d, HW_SDC_VER_REGS
    mov     r9d, 0x400
    call    hw_sdc_prep_qmd
    mov     rdx, [rel hw_va_buf + 8]
    add     rdx, r13
    mov     [rax + 0x160], rdx
    mov     [rax + 0x168], r15
    mov     rdx, [rel hw_seeds + 8]
    mov     [rax + 0x170], rdx
    mov     [rax + 0x178], rbp
    mov     dword [rax + 0x180], HW_SDC_HBM_STRIDE
    mov     rdx, [rel hw_va_meta + 0]
    add     rdx, HW_SDC_META_ERR_OFF
    mov     [rax + 0x188], rdx

    ; GPU 1 verifies GPU 0's buffer over NVLink (src = hw_va_buf[0] + r13, seed0)
    mov     edi, 1
    lea     rsi, [rel k_sdc_hbm_verify_sm70]
    mov     edx, HW_SDC_HBM_GRID
    mov     ecx, HW_SDC_HBM_BLK
    mov     r8d, HW_SDC_VER_REGS
    mov     r9d, 0x400
    call    hw_sdc_prep_qmd
    mov     rdx, [rel hw_va_buf + 0]
    add     rdx, r13
    mov     [rax + 0x160], rdx
    mov     [rax + 0x168], r15
    mov     rdx, [rel hw_seeds + 0]
    mov     [rax + 0x170], rdx
    mov     [rax + 0x178], rbp
    mov     dword [rax + 0x180], HW_SDC_HBM_STRIDE
    mov     rdx, [rel hw_va_meta + 8]
    add     rdx, HW_SDC_META_ERR_OFF
    mov     [rax + 0x188], rdx

    call    hw_sdc_submit_and_wait_active
    test    rax, rax
    js      .fail

    ; Advance rotating chunk offset & accumulate bidirectional NVLink bytes (2 * chunk_sz)
    lea     rax, [r14 * 2]
    add     [rel hw_nvl_bytes], rax
    add     r13, r14
    cmp     r13, [rel hw_buf_bytes]
    jb      .nvl_off_ok
    xor     r13d, r13d
.nvl_off_ok:
    mov     [rel hw_nvl_chunk_off], r13

    ; Check both GPU 0 and GPU 1 NVLink verify error counters
    xor     ebx, ebx
.sk_nvl_chk:
    cmp     ebx, 2
    jae     .sk_post_cycle
    mov     edi, ebx
    call    hw_sdc_read_err_va
    test    rax, rax
    js      .fail_dma
    jz      .sk_nvl_ok
    mov     edi, ebx
    mov     esi, HW_SDC_SUBSYS_NVLINK
    call    hw_sdc_print_fail_detail
    jmp     .fail
.sk_nvl_ok:
    inc     ebx
    jmp     .sk_nvl_chk

    ; --- (D) Timing, Periodic Thermal Re-Seed/Re-Fill, & Progress Logging ---
.sk_post_cycle:
    call    sys_clock_ns
    mov     r12, rax                    ; now_ns
    sub     rax, [rel hw_t_start_ns]
    mov     r13, rax                    ; elapsed_ns

    cmp     r13, [rel hw_target_ns]
    jae     .soak_done

    ; Periodic progress every 5 s while running
    mov     rax, r12
    sub     rax, [rel hw_t_last_log_ns]
    mov     rcx, HW_SDC_LOG_NS
    cmp     rax, rcx
    jb      .chk_refill
    mov     [rel hw_t_last_log_ns], r12
    mov     rax, r13
    xor     edx, edx
    mov     rcx, 1000000000
    div     rcx
    mov     rdi, rax
    call    hw_sdc_print_progress

.chk_refill:
    mov     rax, r12
    sub     rax, [rel hw_t_last_refill_ns]
    mov     rcx, HW_SDC_REFILL_NS
    cmp     rax, rcx
    jb      .soak_cycle
    ; Rotate seeds and re-fill HBM2 under thermal load to toggle every DRAM bit cell!
    mov     [rel hw_t_last_refill_ns], r12
    mov     rax, HW_SDC_SEED_STEP
    add     [rel hw_seeds + 0], rax
    add     [rel hw_seeds + 8], rax
    call    hw_sdc_launch_fill_all
    test    rax, rax
    js      .fail
    jmp     .soak_cycle

.soak_done:
    ; Print final progress line + crisp PASS summary
    mov     rax, r13
    xor     edx, edx
    mov     rcx, 1000000000
    div     rcx
    mov     r14, rax                    ; elapsed_sec
    mov     rdi, r14
    call    hw_sdc_print_progress

    lea     rdi, [rel m_hw_pass1]
    call    sys_write_str
    mov     rdi, r14
    call    sys_print_u64
    lea     rdi, [rel m_hw_pass2]
    call    sys_write_str
    mov     rdi, [rel hw_buf_bytes]
    call    hw_sdc_print_gib_1dp
    lea     rdi, [rel m_hw_pass3]
    call    sys_write_str
    mov     edi, [rel hw_dev_ids + 0]
    call    sys_print_u64
    lea     rdi, [rel m_hw_pass_eq]
    call    sys_write_str
    mov     rdi, [rel hw_gpu_bytes + 0]
    call    hw_sdc_print_gib_1dp

    cmp     dword [rel hw_n_ranks], 2
    jb      .pass_tp1
    lea     rdi, [rel m_hw_pass_g1]
    call    sys_write_str
    mov     rdi, [rel hw_gpu_bytes + 8]
    call    hw_sdc_print_gib_1dp
    lea     rdi, [rel m_hw_pass_nvl]
    call    sys_write_str
    mov     rdi, [rel hw_nvl_bytes]
    call    hw_sdc_print_gib_1dp
    lea     rdi, [rel m_hw_pass_hm2]
    call    sys_write_str
    jmp     .pass_tail
.pass_tp1:
    lea     rdi, [rel m_hw_pass_nskp]
    call    sys_write_str
    lea     rdi, [rel m_hw_pass_hm]
    call    sys_write_str
.pass_tail:
    mov     rdi, [rel hw_hmma_waves]
    call    sys_print_u64
    lea     rdi, [rel m_hw_pass_end]
    call    sys_write_str

    call    hw_sdc_cleanup
    xor     eax, eax
    jmp     .ret

.fail_alloc:
    lea     rdi, [rel m_hw_fail_alloc]
    call    sys_write_str
    jmp     .fail
.fail_dma:
    lea     rdi, [rel m_hw_fail_dma]
    call    sys_write_str
    jmp     .fail
.fail_st_hbm:
    lea     rdi, [rel m_hw_fail_st_h]
    call    sys_write_str
    lea     rax, [rel hw_dev_ids]
    mov     edi, [rax + rbx*4]
    call    sys_print_u64
    lea     rdi, [rel m_hw_nl]
    call    sys_write_str
    jmp     .fail
.fail_st_hmma:
    lea     rdi, [rel m_hw_fail_st_m]
    call    sys_write_str
    lea     rax, [rel hw_dev_ids]
    mov     edi, [rax + rbx*4]
    call    sys_print_u64
    lea     rdi, [rel m_hw_nl]
    call    sys_write_str
.fail:
    call    hw_sdc_cleanup
    mov     rax, -1
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
