; ============================================================================
; async_ce_nvrm.inc — Pure x86-64 NASM Dedicated Async NVLink Copy Engine
;                     (Volta GV100 / NVC3B5 + NVC36F + QMDv02_02 RELEASE1)
;
;   Zero C/C++. Zero libc/libcuda.so. ZERO EDITS to dense/nvrm.asm!
;   Include after nvrm_consts.inc in qwen38_engine.asm (or Gate-1 harness).
;
;   Verified against NVIDIA 580.196.07 open-gpu-kernel-modules SDK headers:
;     - ctrl/ctrl2080/ctrl2080ce.h  (CE_GET_CAPS_V2=0x20802a03, PCE_MASK=0x20802a02)
;     - class/clb0b5sw.h            (NVB0B5_ALLOCATION_PARAMETERS {ver=1, eng})
;     - class/clc3b5.h              (NVC3B5 LAUNCH_DMA, FLUSH_SYS, IADD=0xD4000)
;     - class/clc36f.h + uvm_hal.c  (BOTH SEM_EXECUTE=0x1003 & SEMAPHOREA..D=0x1004)
;     - clc3c0qmd.h                 (QMDv02_02 RELEASE1 RED_ADD=0x84000000)
;     - nvidia-uvm/uvm_user_channel.c (NO FERMI_CONTEXT_SHARE_A on CE; num_resources=0)
;
;   All 6 Mandatory P2 Review Fixes Built-In:
;     1. Dynamic LCE discovery via CE_GET_CAPS_V2 (!GRCE & NVLINK_P2P) + max popcnt(pceMask)
;     2. OMITS FERMI_CONTEXT_SHARE_A: binds GPU_HVASPACE on TSG (NVCHGRP_HVASPACE=+8)
;        and sets NVCHAN_HCTXSHARE=0, NVCHAN_HVASPACE=0 on VOLTA_CHANNEL_GPFIFO_A under TSG
;        (verified against NVIDIA 580 kernel_channel.c:423 & nv_gpu_ops.c:5974,6356,9675!)
;        + IOCTL_UVM_REGISTER_CHANNEL(base=0, length=0 -> num_resources=0)
;     3. Allocates G_CE_PB_VA in SYSMEM (GPU_ALLOC_SYSMEM|CPU|LOW_VA|WC)
;     4. Provides BOTH NVC36F_SEM_EXECUTE (0x1003) & NVC36F_SEMAPHOREA..D (0x1004)
;     5. Provides QMD RELEASE1 atomic RED_ADD 1 (0x84000000) & NVC3B5 atomic IADD 1 (0xD4000)
;     6. Strict NON_PIPELINED (0x38E / 0xD438E) on ALL 2D/1D DMAs + separate NONE flush+rel!
; ============================================================================
%ifndef ASYNC_CE_NVRM_INC
%define ASYNC_CE_NVRM_INC

; --- Imported globals from dense/nvrm.asm (zero edits to nvrm.asm!) ---
extern g_gpu
extern g_gpu1
extern gpu_set_active
extern gpu_alloc
extern gpu_wait_u64
extern g_gpu_poisoned

; --- Mirror nvrm.asm GPU_CTX_SIZE / offsets & alloc flags if not already defined ---
%ifndef GPU_ALLOC_SYSMEM
%define GPU_ALLOC_SYSMEM        1
%define GPU_ALLOC_CPU           2
%define GPU_ALLOC_CONTIG        4
%define GPU_ALLOC_LOW_VA        8
%define GPU_ALLOC_WC            16
%endif

%ifndef GPU_FD_CTL
%define GPU_FD_CTL              0
%define GPU_FD_UVM              4
%define GPU_HROOT               16
%define GPU_HDEVICE             20
%define GPU_HSUBDEV             24
%define GPU_HVASPACE            32
%define GPU_LAST_ERR            84
%define GPU_MMIO_PTR            88
%define GPU_UUID                168
%endif

%ifndef GPFIFO_NUM_ENTRIES
%define GPFIFO_NUM_ENTRIES      0x10000
%define GPFIFO_MASK             0x0ffff
%endif

; NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.hVASpace (nvos.h:2908, offset +8)
%ifndef NVCHGRP_HVASPACE
%define NVCHGRP_HVASPACE        8
%endif

; --- NVIDIA 580 Copy Engine Control Commands & Structs (ctrl2080ce.h) ---
%define NV2080_ENGINE_TYPE_COPY0            0x00000009
%define ACE_MAX_LCES                        10          ; COPY0..COPY9 (0x09..0x12)

%define NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK  0x20802a02
%define NV2080_CTRL_CMD_CE_GET_CAPS_V2      0x20802a03

; NV2080_CTRL_CE_GET_CAPS_V2_PARAMS (8 bytes: u32 ceEngineType, u8 capsTbl[2], pad[2])
%define CE_CAPS_V2_SIZE                     8
%define CE_CAPS_V2_ENGINETYPE               0
%define CE_CAPS_V2_CAPSTBL0                 4
%define CE_CAPS_V2_CAPSTBL1                 5

; capsTbl[0] bitmasks (ctrl2080ce.h:90-97)
%define CE_CAP0_GRCE                        0x01        ; bit 0: sync with GR (MUST be 0!)
%define CE_CAP0_SHARED                      0x02        ; bit 1: shares PCEs with another LCE
%define CE_CAP0_SYSMEM_READ                 0x04        ; bit 2
%define CE_CAP0_SYSMEM_WRITE                0x08        ; bit 3
%define CE_CAP0_NVLINK_P2P                  0x10        ; bit 4: NVLink P2P (MUST be 1!)
%define CE_CAP0_SYSMEM                      0x20        ; bit 5
%define CE_CAP0_P2P                         0x40        ; bit 6
%define CE_CAP0_BL_GT_64K                   0x80        ; bit 7

; NV2080_CTRL_CE_GET_CE_PCE_MASK_PARAMS (8 bytes: u32 ceEngineType, u32 pceMask)
%define CE_PCE_MASK_SIZE                    8
%define CE_PCE_MASK_ENGINETYPE              0
%define CE_PCE_MASK_VALUE                   4

; NVB0B5_ALLOCATION_PARAMETERS (clb0b5sw.h, 8 bytes)
%define NVB0B5_ALLOC_SIZE                   8
%define NVB0B5_ALLOC_VERSION                0           ; 1 = NV2080_ENGINE_TYPE ordinal
%define NVB0B5_ALLOC_ENGINETYPE             4           ; 0x09 + lce_id
%define NVB0B5_VERSION_1                    1

; --- Volta NVC36F Host Semaphore Acquire Methods (clc36f.h & uvm_hal.c) ---
; Path A: NVC36F_SEM_ADDR_LO..SEM_EXECUTE (0x5c..0x6c, 5 payload dwords = 6 dwords w/ hdr)
%define NVC36F_SEM_EXEC_ACQ32_CIRC_GEQ      0x00001003  ; ACQ_CIRC_GEQ(3)|32BIT(0<<24)|SWITCH_TSG_EN(1<<12)
; Path B: NVC36F_SEMAPHOREA..D (0x10..0x1c, 4 payload dwords = 5 dwords w/ hdr, Maxwell/Volta UVM HAL!)
%define NVC36F_SEMAPHOREA                   0x0010
%define NVC36F_SEMAPHORED_ACQ_GEQ           0x00001004  ; OPERATION_ACQ_GEQ(4)|ACQUIRE_SWITCH_ENABLED(1<<12)

; --- Volta NVC3B5 Copy Engine Methods & LAUNCH_DMA Flags (clc3b5.h) ---
%ifndef NVC3B5_PITCH_IN
%define NVC3B5_PITCH_IN                     0x0410
%define NVC3B5_PITCH_OUT                    0x0414
%define NVC3B5_LINE_COUNT                   0x041c
%endif

; Bitfield constants (clc3b5.h:68-123)
%define NVC3B5_LDMA_TYPE_NONE               0x00000000  ; bits 1:0 = 0
%define NVC3B5_LDMA_TYPE_PIPELINED          0x00000001  ; bits 1:0 = 1 (AVOID on DMA #2!)
%define NVC3B5_LDMA_TYPE_NON_PIPELINED      0x00000002  ; bits 1:0 = 2 (STRICT NON_PIPELINED!)
%define NVC3B5_LDMA_FLUSH_EN                0x00000004  ; bit  2   = FLUSH_ENABLE_TRUE
%define NVC3B5_LDMA_FLUSH_SYS               0x00000000  ; bit 25   = 0 (FLUSH_TYPE_SYS)
%define NVC3B5_LDMA_FLUSH_GL                0x02000000  ; bit 25   = 1 (FLUSH_TYPE_GL)
%define NVC3B5_LDMA_SEM_REL_1W              0x00000008  ; bits 4:3 = RELEASE_ONE_WORD_SEMAPHORE
%define NVC3B5_LDMA_PITCH_BOTH              0x00000180  ; bits 8:7 = SRC_PITCH | DST_PITCH
%define NVC3B5_LDMA_MULTI_LINE              0x00000200  ; bit  9   = MULTI_LINE_ENABLE_TRUE
; Atomic unsigned IADD reduction (bits 17:14=5 [0x14000] | bit 18=1 [0x40000] | bit 19=1 [0x80000])
%define NVC3B5_LDMA_SEM_RED_IADD_U32        0x000d4000

; Pre-composed verified LAUNCH_DMA control words:
%define NVC3B5_DMA_1D_NP                    0x00000182  ; 1D pitch NON_PIPELINED (no sem, no flush)
%define NVC3B5_DMA_1D_NP_FLUSH_REL1W        0x0000018e  ; 1D pitch NON_PIPELINED + FLUSH_SYS + REL_1W
%define NVC3B5_DMA_1D_NP_FLUSH_IADD1        0x000d418e  ; 1D pitch NON_PIPELINED + FLUSH_SYS + REL_1W + IADD
%define NVC3B5_DMA_2D_NP_FLUSH_REL1W        0x0000038e  ; 2D pitch NON_PIPELINED + FLUSH_SYS + REL_1W
%define NVC3B5_DMA_2D_NP_FLUSH_IADD1        0x000d438e  ; 2D pitch NON_PIPELINED + FLUSH_SYS + REL_1W + IADD
%define NVC3B5_DMA_NONE_FLUSH_REL1W         0x0000000c  ; Separate flush+release (DATA_TRANSFER_TYPE=NONE)
%define NVC3B5_DMA_NONE_FLUSH_IADD1         0x000d400c  ; Separate flush+IADD 1  (DATA_TRANSFER_TYPE=NONE)

; --- Volta QMDv02_02 RELEASE1 Hardware Atomic RED_ADD (clc3c0qmd.h:66,182-204) ---
%define QMD_DW4_REL1_EN                     0x00000800  ; DW4 bit 11: SEMAPHORE_RELEASE_ENABLE1
%define QMD_REL1_ADDR_LO_OFF                (26 * 4)    ; DW26: RELEASE1_ADDRESS_LOWER
%define QMD_REL1_ADDR_HI_OFF                (27 * 4)    ; DW27: ADDR_UPPER[7:0] | RED_OP[22:20] | FMT[25:24] | RED_EN[26] | 1W[31]
%define QMD_REL1_PAYLOAD_OFF                (28 * 4)    ; DW28: RELEASE1_PAYLOAD
%define QMD_REL1_STRUCT_1W                  0x80000000  ; DW27[31]=1: ONE_WORD (overwrite)
%define QMD_REL1_RED_ADD_1W                 0x84000000  ; DW27[31]=1 (1W) | DW27[26]=1 (RED_EN) | RED_ADD(0) | U32(0)

; --- Async CE GPFIFO & Sysmem Pushbuffer Layout ---
%define ACE_GPFIFO_BYTES                    (1 << 20)   ; 1 MiB VRAM: ring(+0..+0x7ffff), USERD(+0x80000)
%define ACE_USERD_OFF                       0x080000
%define ACE_PB_BYTES                        0x010000    ; 64 KiB SYSMEM: PB(+0..+0x7fff), host sem(+0x8000)
%define ACE_HOST_SEM_OFF                    0x008000

; --- Per-GPU Async CE Context Struct (128 bytes per rank, g_async_ce[2]) ---
%define ACE_LCE_ID                          0           ; u32 (0..9)
%define ACE_ENGINE_TYPE                     4           ; u32 (0x09 + lce_id)
%define ACE_PCE_MASK                        8           ; u32
%define ACE_PCE_COUNT                       12          ; u32
%define ACE_CAPS0                           16          ; u32 (capsTbl[0])
%define ACE_CAPS1                           20          ; u32 (capsTbl[1])
%define ACE_HCHGRP                          24          ; u32 (KEPLER_CHANNEL_GROUP_A)
%define ACE_HCHAN                           28          ; u32 (VOLTA_CHANNEL_GPFIFO_A)
%define ACE_HOBJ_CE                         32          ; u32 (VOLTA_DMA_COPY_A)
%define ACE_TOKEN                           36          ; u32 (BAR0 doorbell work-submit token)
%define ACE_GPFIFO_HMEM                     40          ; u32
%define ACE_PB_HMEM                         44          ; u32
%define ACE_GPFIFO_VA                       48          ; u64 (1 MiB VRAM ring + USERD)
%define ACE_PB_VA                           56          ; u64 (64 KiB SYSMEM static PB + host sem!)
%define ACE_PUT                             64          ; u64 (monotonic GPFIFO put counter)
%define ACE_SEM_SEQ                         72          ; u64 (monotonic host completion sem seq)
%define ACE_GPU_CTX                         80          ; u64 (&g_gpu or &g_gpu1)
%define ACE_INITIALIZED                     88          ; u32 (1 if active)
%define ACE_LAST_ERR                        92          ; u32 (last RM / UVM error code)
%define ACE_CTX_SIZE                        128

section .bss
alignb 64
g_async_ce:         resb (ACE_CTX_SIZE * 2)
alignb 64
g_ace_tmp_params:   resb 512

section .text

; ----------------------------------------------------------------------------
; Private self-contained NVRM / UVM syscall helpers (0 edits to dense/nvrm.asm!)
; ----------------------------------------------------------------------------
ace_zero_mem:
    push    rdi
    xor     eax, eax
    rep     stosb
    pop     rdi
    ret

; ace_popcnt32(edi = mask) -> eax = bit count (portable, needs no POPCNT ISA flag)
ace_popcnt32:
    xor     eax, eax
    mov     ecx, edi
.lp:
    test    ecx, ecx
    jz      .done
    lea     edx, [ecx - 1]
    and     ecx, edx
    inc     eax
    jmp     .lp
.done:
    ret

; ace_gpu_ctx(edi = rank) -> rax = &g_gpu (rank 0) or &g_gpu1 (rank != 0)
ace_gpu_ctx:
    lea     rax, [rel g_gpu]
    lea     rcx, [rel g_gpu1]
    test    edi, edi
    cmovnz  rax, rcx
    ret

; ace_ctx_ptr(edi = rank) -> rax = &g_async_ce[rank]
ace_ctx_ptr:
    lea     rax, [rel g_async_ce]
    test    edi, edi
    jz      .r0
    add     rax, ACE_CTX_SIZE
.r0:
    ret

; ace_rm_alloc(rbx = gpu_ctx, edi = hParent, esi = hClass, rdx = pParams, ecx = paramsSize)
;   -> eax = hNew (0 on error)
ace_rm_alloc:
    sub     rsp, NVOS21_SIZE + 8
    mov     r8d, [rbx + GPU_HROOT]
    mov     dword [rsp + NVOS21_HROOT], r8d
    mov     dword [rsp + NVOS21_HPARENT], edi
    mov     dword [rsp + NVOS21_HNEW], 0                ; RM auto-allocates unique handle!
    mov     dword [rsp + NVOS21_HCLASS], esi
    mov     qword [rsp + NVOS21_PPARMS], rdx
    mov     dword [rsp + NVOS21_PARMSSIZE], ecx
    mov     dword [rsp + NVOS21_STATUS], 0

    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .err_sys
    mov     eax, [rsp + NVOS21_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err
    mov     eax, [rsp + NVOS21_HNEW]
    add     rsp, NVOS21_SIZE + 8
    ret
.err_sys:
    mov     [rbx + GPU_LAST_ERR], eax
.err:
    xor     eax, eax
    add     rsp, NVOS21_SIZE + 8
    ret

; ace_rm_control(rbx = gpu_ctx, edi = hObject, esi = cmd, rdx = pParams, ecx = paramsSize)
;   -> eax = rmStatus (0 = NV_OK, -1 on syscall err)
ace_rm_control:
    sub     rsp, NVOS54_SIZE + 8
    mov     r8d, [rbx + GPU_HROOT]
    mov     dword [rsp + NVOS54_HCLIENT], r8d
    mov     dword [rsp + NVOS54_HOBJECT], edi
    mov     dword [rsp + NVOS54_CMD], esi
    mov     dword [rsp + NVOS54_FLAGS], 0
    mov     qword [rsp + NVOS54_PARAMS], rdx
    mov     dword [rsp + NVOS54_PARAMSSIZE], ecx
    mov     dword [rsp + NVOS54_STATUS], 0

    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .err_sys
    mov     eax, [rsp + NVOS54_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    add     rsp, NVOS54_SIZE + 8
    ret
.err_sys:
    mov     [rbx + GPU_LAST_ERR], eax
    mov     eax, -1
    add     rsp, NVOS54_SIZE + 8
    ret

; ============================================================================
; ace_discover_nvlink_lce(rbx = gpu_ctx, r12 = ace_ctx) -> eax = 0 on success, <0 if none
;   Scans COPY0..COPY9 (engineType = 0x09 + lce_id):
;     - Queries NV2080_CTRL_CMD_CE_GET_CAPS_V2 (0x20802a03, 8 B)
;     - Requires !CE_GRCE (bit 0 == 0) && CE_NVLINK_P2P (bit 4 == 1)
;     - Queries NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK (0x20802a02, 8 B)
;     - Picks max popcnt(pceMask); ties broken by !CE_SHARED (bit 1 == 0)
; ============================================================================
ace_discover_nvlink_lce:
    push    rbp
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                         ; [rsp+0]=best_lce, [rsp+4]=best_score, [rsp+8]=cur_caps0, [rsp+12]=cur_caps1

    mov     dword [rsp + 0], -1             ; best_lce = -1
    mov     dword [rsp + 4], -1             ; best_score = (pce_cnt << 1) | (!shared)
    xor     r13d, r13d                      ; lce_id = 0..9

.scan_lp:
    cmp     r13d, ACE_MAX_LCES
    jae     .scan_done

    lea     r14d, [r13d + NV2080_ENGINE_TYPE_COPY0]

    ; 1. NV2080_CTRL_CMD_CE_GET_CAPS_V2 (0x20802a03, 8 bytes)
    lea     rdx, [rel g_ace_tmp_params]
    mov     qword [rdx], 0
    mov     [rdx + CE_CAPS_V2_ENGINETYPE], r14d
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_CE_GET_CAPS_V2
    mov     ecx, CE_CAPS_V2_SIZE
    call    ace_rm_control
    test    eax, eax
    jnz     .scan_next

    lea     rdx, [rel g_ace_tmp_params]
    movzx   eax, byte [rdx + CE_CAPS_V2_CAPSTBL0]
    movzx   ecx, byte [rdx + CE_CAPS_V2_CAPSTBL1]
    mov     [rsp + 8], eax
    mov     [rsp + 12], ecx

    ; Filter: MUST be !CE_GRCE (bit 0 == 0) AND CE_NVLINK_P2P (bit 4 == 1)!
    test    eax, CE_CAP0_GRCE
    jnz     .scan_next
    test    eax, CE_CAP0_NVLINK_P2P
    jz      .scan_next

    ; 2. NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK (0x20802a02, 8 bytes)
    lea     rdx, [rel g_ace_tmp_params]
    mov     qword [rdx], 0
    mov     [rdx + CE_PCE_MASK_ENGINETYPE], r14d
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK
    mov     ecx, CE_PCE_MASK_SIZE
    call    ace_rm_control
    test    eax, eax
    jnz     .scan_next

    lea     rdx, [rel g_ace_tmp_params]
    mov     r15d, [rdx + CE_PCE_MASK_VALUE] ; pceMask
    test    r15d, r15d
    jz      .scan_next

    mov     edi, r15d
    call    ace_popcnt32                    ; eax = popcnt(pceMask)
    mov     ebp, eax                        ; ebp = pce_count

    ; score = (pce_count << 1) | ((caps0 & CE_CAP0_SHARED) == 0 ? 1 : 0)
    shl     eax, 1
    mov     ecx, [rsp + 8]
    test    ecx, CE_CAP0_SHARED
    jnz     .has_score
    or      eax, 1
.has_score:
    cmp     eax, [rsp + 4]
    jle     .scan_next

    mov     [rsp + 4], eax
    mov     [rsp + 0], r13d
    mov     [r12 + ACE_LCE_ID], r13d
    mov     [r12 + ACE_ENGINE_TYPE], r14d
    mov     [r12 + ACE_PCE_MASK], r15d
    mov     [r12 + ACE_PCE_COUNT], ebp
    mov     eax, [rsp + 8]
    mov     [r12 + ACE_CAPS0], eax
    mov     eax, [rsp + 12]
    mov     [r12 + ACE_CAPS1], eax

.scan_next:
    inc     r13d
    jmp     .scan_lp

.scan_done:
    cmp     dword [rsp + 0], 0
    jl      .none_found
    xor     eax, eax
    jmp     .ret
.none_found:
    mov     eax, -101                       ; No eligible !GRCE && NVLINK_P2P LCE found
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    ret

; ============================================================================
; ace_init_rank(edi = rank [0 or 1]) -> eax = 0 on success, <0 stage error code
;   Allocates an independent dedicated Async NVLink CE TSG + Channel + NVC3B5
;   object on rank's GV100 GPU with ZERO edits to dense/nvrm.asm.
; ============================================================================
ace_init_rank:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                         ; [rsp+0]=rank

    mov     [rsp + 0], edi
    call    ace_gpu_ctx
    mov     rbx, rax                        ; rbx = &g_gpu or &g_gpu1
    mov     edi, [rsp + 0]
    call    ace_ctx_ptr
    mov     r12, rax                        ; r12 = &g_async_ce[rank]

    ; Zero Async CE context
    mov     rdi, r12
    mov     rcx, ACE_CTX_SIZE
    call    ace_zero_mem
    mov     [r12 + ACE_GPU_CTX], rbx

    ; Switch nvrm active GPU to rank so gpu_alloc targets the right GPU
    mov     edi, [rsp + 0]
    call    gpu_set_active

    ; Step 1: Discover best Async NVLink P2P LCE (!GRCE && NVLINK_P2P, max PCEs)
    call    ace_discover_nvlink_lce
    test    eax, eax
    js      .fail
    mov     r14d, [r12 + ACE_ENGINE_TYPE]   ; r14d = 0x09 + lce_id

    ; Step 2: Allocate KEPLER_CHANNEL_GROUP_A (TSG) bound to GPU_HVASPACE + engineType!
    ;   MANDATORY (nv_gpu_ops.c:6356-6365 & 9675): TSG MUST carry GPU_HVASPACE at +8 so
    ;   RM's legacy ctxshare attaches the CE channel to the UVM VASpace (not default device VA)!
    lea     rdi, [rel g_ace_tmp_params]
    mov     rcx, NVCHGRP_SIZE
    call    ace_zero_mem
    lea     rdx, [rel g_ace_tmp_params]
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + NVCHGRP_HVASPACE], eax
    mov     [rdx + NVCHGRP_ENGINETYPE], r14d
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, KEPLER_CHANNEL_GROUP_A
    mov     ecx, NVCHGRP_SIZE
    call    ace_rm_alloc
    test    eax, eax
    jz      .err_tsg
    mov     [r12 + ACE_HCHGRP], eax

    ; Step 3: Allocate 1 MiB contiguous low-VA VRAM for CE GPFIFO ring + USERD (WC CPU mapped)
    mov     rdi, ACE_GPFIFO_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_CONTIG | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err_gpfifo
    mov     [r12 + ACE_GPFIFO_VA], rax
    mov     [r12 + ACE_GPFIFO_HMEM], edx

    ; Step 4: Allocate 64 KiB SYSMEM for G_CE_PB_VA (static pushbuf + host sem, WC CPU mapped!)
    mov     rdi, ACE_PB_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err_pb
    mov     [r12 + ACE_PB_VA], rax
    mov     [r12 + ACE_PB_HMEM], edx
    ; Zero initial host completion semaphore
    mov     qword [rax + ACE_HOST_SEM_OFF], 0

    ; Step 5: Allocate 4 MiB sysmem error notifier for Async CE channel
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err_notif
    mov     r13d, edx                       ; r13d = hMem_err

    ; Step 6: Allocate VOLTA_CHANNEL_GPFIFO_A under TSG:
    ;         NVCHAN_HCTXSHARE = 0 (OMIT FERMI_CONTEXT_SHARE_A — no subcontext on CE!),
    ;         NVCHAN_HVASPACE  = 0 (MANDATORY under TSG! kernel_channel.c:423 rejects non-zero
    ;                               hVASpace on TSG children with NV_ERR_INVALID_ARGUMENT;
    ;                               0 inherits GPU_HVASPACE from parent TSG [nv_gpu_ops.c:5974]!),
    ;         NVCHAN_ENGINETYPE = 0x09 + lce_id
    lea     rdi, [rel g_ace_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    ace_zero_mem
    lea     rdx, [rel g_ace_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r13d
    mov     eax, [r12 + ACE_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_HUSERD_MEM], eax
    mov     rax, [r12 + ACE_GPFIFO_VA]
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     dword [rdx + NVCHAN_HCTXSHARE], 0           ; MANDATORY: 0 (no subcontext on CE!)
    mov     dword [rdx + NVCHAN_HVASPACE], 0            ; MANDATORY under TSG (inherits TSG hVASpace!)
    mov     qword [rdx + NVCHAN_USERD_OFF], ACE_USERD_OFF
    mov     [rdx + NVCHAN_ENGINETYPE], r14d

    mov     edi, [r12 + ACE_HCHGRP]
    mov     esi, VOLTA_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    call    ace_rm_alloc
    test    eax, eax
    jz      .err_chan
    mov     [r12 + ACE_HCHAN], eax

    ; Step 7: Allocate VOLTA_DMA_COPY_A (0xC3B5) passing NVB0B5_ALLOCATION_PARAMETERS
    lea     rdx, [rel g_ace_tmp_params]
    mov     dword [rdx + NVB0B5_ALLOC_VERSION], NVB0B5_VERSION_1
    mov     [rdx + NVB0B5_ALLOC_ENGINETYPE], r14d
    mov     edi, [r12 + ACE_HCHAN]
    mov     esi, VOLTA_DMA_COPY_A
    mov     ecx, NVB0B5_ALLOC_SIZE
    call    ace_rm_alloc
    test    eax, eax
    jz      .err_ceobj
    mov     [r12 + ACE_HOBJ_CE], eax

    ; Step 8: Query BAR0 work-submit doorbell token
    lea     rdx, [rel g_ace_tmp_params]
    mov     dword [rdx], -1
    mov     edi, [r12 + ACE_HCHAN]
    mov     esi, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
    mov     ecx, CTRL_TOKEN_SIZE
    call    ace_rm_control
    test    eax, eax
    jnz     .err_tok
    lea     rdx, [rel g_ace_tmp_params]
    mov     eax, [rdx]
    mov     [r12 + ACE_TOKEN], eax

    ; Step 9: IOCTL_UVM_REGISTER_CHANNEL (base = 0, length = 0 -> num_resources = 0!)
    lea     rdi, [rel g_ace_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    ace_zero_mem
    lea     rdx, [rel g_ace_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [r12 + ACE_HCHAN]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     qword [rdx + UVM_REGCH_BASE], 0             ; num_resources == 0 (uvm_user_channel.c:192)
    mov     qword [rdx + UVM_REGCH_LENGTH], 0
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .err_uvm_sys
    lea     rdx, [rel g_ace_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err_uvm
    jmp     .uvm_ok
.err_uvm_sys:
    mov     [rbx + GPU_LAST_ERR], eax
    jmp     .err_uvm
.uvm_ok:

    ; Step 10: Schedule Async CE TSG (bEnable = 1, CTRL_SCHED_ACTUAL_SIZE = 3!)
    lea     rdx, [rel g_ace_tmp_params]
    mov     dword [rdx], 1
    mov     edi, [r12 + ACE_HCHGRP]
    mov     esi, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, CTRL_SCHED_ACTUAL_SIZE
    call    ace_rm_control
    test    eax, eax
    jnz     .err_sched

    ; Step 11: Bind subchannel 4 -> VOLTA_DMA_COPY_A and verify doorbell round-trip!
    mov     rdi, [r12 + ACE_PB_VA]
    mov     r8, rdi                                     ; pb start
    lea     r9, [rdi + ACE_HOST_SEM_OFF]                ; host sem VA
    inc     qword [r12 + ACE_SEM_SEQ]
    mov     r10, [r12 + ACE_SEM_SEQ]

    mov     dword [rdi + 0], NVM_HDR(4, NVC3C0_SET_OBJECT, 1)
    mov     dword [rdi + 4], VOLTA_DMA_COPY_A
    add     rdi, 8
    mov     rsi, r9
    mov     rdx, r10
    call    ace_pb_emit_rel64_host                      ; rax = end ptr

    sub     rax, r8
    shr     rax, 2                                      ; dword count
    mov     edi, [rsp + 0]                              ; rank
    mov     rsi, r8                                     ; pb_va
    mov     edx, eax                                    ; num_dwords
    call    ace_submit

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64
    test    rax, rax
    js      .err_init_wait

    mov     dword [r12 + ACE_INITIALIZED], 1
    xor     eax, eax
    jmp     .ret

.err_tsg:       mov eax, -102
                jmp .fail
.err_gpfifo:    mov eax, -103
                jmp .fail
.err_pb:        mov eax, -104
                jmp .fail
.err_notif:     mov eax, -105
                jmp .fail
.err_chan:      mov eax, -106
                jmp .fail
.err_ceobj:     mov eax, -107
                jmp .fail
.err_tok:       mov eax, -108
                jmp .fail
.err_uvm:       mov eax, -109
                jmp .fail
.err_sched:     mov eax, -110
                jmp .fail
.err_init_wait: mov eax, -111
.fail:
    mov     ecx, [rbx + GPU_LAST_ERR]
    mov     [r12 + ACE_LAST_ERR], ecx
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; ace_submit(edi = rank, rsi = pushbuf_va, edx = num_dwords) -> void
;   Submits pushbuffer to rank's dedicated Async CE channel & rings BAR0 doorbell.
;   Includes SFENCE ordering around sysmem WC pushbuffer, GPFIFO, USERD, and MMIO.
; ============================================================================
ace_submit:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .ace_sub_poisoned
    push    r9
    push    r10
    call    ace_ctx_ptr
    mov     r8, rax                         ; r8 = &g_async_ce[rank]
    mov     rcx, [r8 + ACE_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK

    mov     eax, edx                        ; zero-extend num_dwords
    shl     rax, 42
    mov     r10, (1 << 41)                  ; GP_ENTRY1_FETCH_UNCONDITIONAL
    or      rax, r10
    or      rax, rsi                        ; pushbuf_va (4-byte aligned, <40-bit)

    sfence                                  ; flush sysmem WC pushbuffer writes before GPFIFO!
    mov     r10, [r8 + ACE_GPFIFO_VA]
    mov     [r10 + r9*8], rax
    inc     rcx
    mov     [r8 + ACE_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     dword [r10 + ACE_USERD_OFF + USERD_GPPUT], ecx
    sfence
    mov     r11, [r8 + ACE_GPU_CTX]
    mov     r11, [r11 + GPU_MMIO_PTR]
    mov     eax, [r8 + ACE_TOKEN]
    mov     dword [r11 + USERMODE_DOORBELL_OFF], eax
    sfence
    pop     r10
    pop     r9
.ace_sub_poisoned:
    ret

; ============================================================================
; Volta QMDv02_02 RELEASE1 Helpers (0 BAR1 WC QMD writes per forward call!)
; ============================================================================

; ace_qmd_wire_rel1_red_add1(rdi = qmd_ptr, rsi = target_va) -> void
;   Wires QMD RELEASE1 atomic unsigned 32-bit RED_ADD 1 to target_va (<40-bit VA)
;   AND forces QMD_DW11_SYSMEMBAR so all SM stores flush before RELEASE1 fires!
ace_qmd_wire_rel1_red_add1:
    or      dword [rdi + 4*4], QMD_DW4_REL1_EN
    mov     dword [rdi + 11*4], QMD_DW11_SYSMEMBAR
    mov     [rdi + QMD_REL1_ADDR_LO_OFF], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL1_RED_ADD_1W                    ; 0x84000000
    mov     [rdi + QMD_REL1_ADDR_HI_OFF], eax
    mov     dword [rdi + QMD_REL1_PAYLOAD_OFF], 1
    ret

; ace_qmd_wire_rel1_overwrite(rdi = qmd_ptr, rsi = target_va, edx = payload) -> void
;   Wires QMD RELEASE1 non-reduction 1-word overwrite (for Stage 1 / Gate-1 tests).
ace_qmd_wire_rel1_overwrite:
    or      dword [rdi + 4*4], QMD_DW4_REL1_EN
    mov     dword [rdi + 11*4], QMD_DW11_SYSMEMBAR
    mov     [rdi + QMD_REL1_ADDR_LO_OFF], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL1_STRUCT_1W                     ; 0x80000000
    mov     [rdi + QMD_REL1_ADDR_HI_OFF], eax
    mov     [rdi + QMD_REL1_PAYLOAD_OFF], edx
    ret

; ============================================================================
; NVC36F Hardware Semaphore Acquire & Host Release Pushbuffer Builders
;   All return rax = updated pushbuffer pointer (byte-aligned to 4 bytes).
; ============================================================================

; ace_pb_emit_acq_exec(rdi = pb, rsi = sem_va, edx = expected_u32) -> rax = pb + 24 (6 dwords)
;   Path A: Volta/Turing NVC36F_SEM_ADDR_LO..SEM_EXECUTE (0x5c..0x6c), 0x00001003.
;   NOTE: expected_u32 patch offset is [pb_before + 12] (dword index 3)!
ace_pb_emit_acq_exec:
    mov     dword [rdi + 0],  NVM_HDR(0, NVC36F_SEM_ADDR_LO, 5)
    mov     [rdi + 4],        esi                       ; SEM_ADDR_LO
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    mov     [rdi + 8],        eax                       ; SEM_ADDR_HI
    mov     [rdi + 12],       edx                       ; SEM_PAYLOAD_LO (patch target!)
    mov     dword [rdi + 16], 0                         ; SEM_PAYLOAD_HI
    mov     dword [rdi + 20], NVC36F_SEM_EXEC_ACQ32_CIRC_GEQ ; 0x00001003
    lea     rax, [rdi + 24]
    ret

; ace_pb_emit_acq_legacy(rdi = pb, rsi = sem_va, edx = expected_u32) -> rax = pb + 20 (5 dwords)
;   Path B: Maxwell/Volta UVM HAL NVC36F_SEMAPHOREA..D (0x10..0x1c), 0x00001004!
;   NOTE: SEMAPHOREA takes UPPER first, SEMAPHOREB takes LOWER!
;   NOTE: expected_u32 patch offset is [pb_before + 12] (dword index 3 — SAME as Path A!).
ace_pb_emit_acq_legacy:
    mov     dword [rdi + 0],  NVM_HDR(0, NVC36F_SEMAPHOREA, 4)
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    mov     [rdi + 4],        eax                       ; SEMAPHOREA (OFFSET_UPPER[7:0])
    mov     [rdi + 8],        esi                       ; SEMAPHOREB (OFFSET_LOWER[31:2])
    mov     [rdi + 12],       edx                       ; SEMAPHOREC (PAYLOAD — patch target!)
    mov     dword [rdi + 16], NVC36F_SEMAPHORED_ACQ_GEQ ; 0x00001004
    lea     rax, [rdi + 20]
    ret

; ace_pb_emit_rel64_host(rdi = pb, rsi = sem_va, rdx = val64) -> rax = pb + 32 (8 dwords)
;   64-bit host completion release + NON_STALL_INTR on subchannel 0.
ace_pb_emit_rel64_host:
    mov     dword [rdi + 0],  NVM_HDR(0, NVC36F_SEM_ADDR_LO, 5)
    mov     [rdi + 4],        esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    mov     [rdi + 8],        eax
    mov     [rdi + 12],       edx
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 16],       eax
    mov     dword [rdi + 20], NVC36F_SEM_EXEC_REL64
    mov     dword [rdi + 24], NVM_HDR(0, NVC36F_NON_STALL_INTR, 1)
    mov     dword [rdi + 28], 0
    lea     rax, [rdi + 32]
    ret

; ============================================================================
; NVC3B5 1D & 2D Async DMA + Atomic IADD 1 + Separate NONE Flush+Release Builders
;   ALL DMAs use strict NON_PIPELINED (0x182 / 0x18E / 0xD418E / 0x38E / 0xD438E)!
; ============================================================================

; ace_pb_emit_dma_1d_bare(rdi = pb, rsi = src_va, rdx = dst_va, ecx = bytes) -> rax = pb + 36 (9 dwords)
;   1D contiguous pitch NON_PIPELINED copy with NO semaphore release (pair with
;   ace_pb_emit_flush_rel_iadd1 / ace_pb_emit_flush_rel_overwrite for Gate-1!).
ace_pb_emit_dma_1d_bare:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 4)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax                       ; OFFSET_IN_UPPER
    mov     [rdi + 8],        esi                       ; OFFSET_IN_LOWER
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 12],       eax                       ; OFFSET_OUT_UPPER
    mov     [rdi + 16],       edx                       ; OFFSET_OUT_LOWER
    mov     dword [rdi + 20], NVM_HDR(4, NVC3B5_LINE_LENGTH_IN, 1)
    mov     [rdi + 24],       ecx                       ; LINE_LENGTH_IN (bytes)
    mov     dword [rdi + 28], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 32], NVC3B5_DMA_1D_NP          ; 0x00000182
    lea     rax, [rdi + 36]
    ret

; ace_pb_emit_dma_1d_iadd1(rdi = pb, rsi = src_va, rdx = dst_va, ecx = bytes, r8 = peer_sem_va)
;   -> rax = pb + 52 (13 dwords)
;   Primary Design E-Hybrid Option B DMA: 1D contiguous NON_PIPELINED + FLUSH_SYS + IADD 1!
;   ZERO per-call PB payload patches needed!
ace_pb_emit_dma_1d_iadd1:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 4)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax
    mov     [rdi + 8],        esi
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 12],       eax
    mov     [rdi + 16],       edx
    mov     dword [rdi + 20], NVM_HDR(4, NVC3B5_LINE_LENGTH_IN, 1)
    mov     [rdi + 24],       ecx
    mov     dword [rdi + 28], NVM_HDR(4, NVC3B5_SET_SEMAPHORE_A, 3)
    mov     rax, r8
    shr     rax, 32
    mov     [rdi + 32],       eax                       ; SET_SEMAPHORE_A (UPPER)
    mov     [rdi + 36],       r8d                       ; SET_SEMAPHORE_B (LOWER)
    mov     dword [rdi + 40], 1                         ; SET_SEMAPHORE_PAYLOAD = 1 (atomic IADD!)
    mov     dword [rdi + 44], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 48], NVC3B5_DMA_1D_NP_FLUSH_IADD1 ; 0x000D418E
    lea     rax, [rdi + 52]
    ret

; ace_pb_emit_dma_1d_overwrite(rdi = pb, rsi = src_va, rdx = dst_va, ecx = bytes,
;                              r8 = peer_sem_va, r9d = payload) -> rax = pb + 52 (13 dwords)
ace_pb_emit_dma_1d_overwrite:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 4)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax
    mov     [rdi + 8],        esi
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 12],       eax
    mov     [rdi + 16],       edx
    mov     dword [rdi + 20], NVM_HDR(4, NVC3B5_LINE_LENGTH_IN, 1)
    mov     [rdi + 24],       ecx
    mov     dword [rdi + 28], NVM_HDR(4, NVC3B5_SET_SEMAPHORE_A, 3)
    mov     rax, r8
    shr     rax, 32
    mov     [rdi + 32],       eax
    mov     [rdi + 36],       r8d
    mov     [rdi + 40],       r9d
    mov     dword [rdi + 44], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 48], NVC3B5_DMA_1D_NP_FLUSH_REL1W ; 0x0000018E
    lea     rax, [rdi + 52]
    ret

; ace_pb_emit_dma_2d_iadd1(rdi = pb, rsi = src_va, rdx = dst_va, ecx = pitch_bytes,
;                          r8d = line_len_bytes, r9d = line_count, [rsp+8] = peer_sem_va)
;   -> rax = pb + 60 (15 dwords)
;   2D pitch NON_PIPELINED (STRICT 0x000D438E on BOTH DMA #1 and DMA #2!) + FLUSH_SYS + IADD 1.
ace_pb_emit_dma_2d_iadd1:
    mov     r10, [rsp + 8]                              ; peer_sem_va
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 8)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax                       ; OFFSET_IN_UPPER
    mov     [rdi + 8],        esi                       ; OFFSET_IN_LOWER
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 12],       eax                       ; OFFSET_OUT_UPPER
    mov     [rdi + 16],       edx                       ; OFFSET_OUT_LOWER
    mov     [rdi + 20],       ecx                       ; PITCH_IN
    mov     [rdi + 24],       ecx                       ; PITCH_OUT
    mov     [rdi + 28],       r8d                       ; LINE_LENGTH_IN
    mov     [rdi + 32],       r9d                       ; LINE_COUNT
    mov     dword [rdi + 36], NVM_HDR(4, NVC3B5_SET_SEMAPHORE_A, 3)
    mov     rax, r10
    shr     rax, 32
    mov     [rdi + 40],       eax                       ; SET_SEMAPHORE_A
    mov     [rdi + 44],       r10d                      ; SET_SEMAPHORE_B
    mov     dword [rdi + 48], 1                         ; PAYLOAD = 1 (atomic IADD!)
    mov     dword [rdi + 52], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 56], NVC3B5_DMA_2D_NP_FLUSH_IADD1 ; 0x000D438E (STRICT NON_PIPELINED!)
    lea     rax, [rdi + 60]
    ret

; ace_pb_emit_dma_2d_overwrite(rdi = pb, rsi = src_va, rdx = dst_va, ecx = pitch_bytes,
;                              r8d = line_len_bytes, r9d = line_count,
;                              [rsp+8] = peer_sem_va, [rsp+16] = payload_u32)
;   -> rax = pb + 60 (15 dwords)
;   2D pitch NON_PIPELINED (STRICT 0x0000038E!) + FLUSH_SYS + REL_1W overwrite.
ace_pb_emit_dma_2d_overwrite:
    mov     r10, [rsp + 8]                              ; peer_sem_va
    mov     r11d, [rsp + 16]                            ; payload_u32
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 8)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax
    mov     [rdi + 8],        esi
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 12],       eax
    mov     [rdi + 16],       edx
    mov     [rdi + 20],       ecx
    mov     [rdi + 24],       ecx
    mov     [rdi + 28],       r8d
    mov     [rdi + 32],       r9d
    mov     dword [rdi + 36], NVM_HDR(4, NVC3B5_SET_SEMAPHORE_A, 3)
    mov     rax, r10
    shr     rax, 32
    mov     [rdi + 40],       eax
    mov     [rdi + 44],       r10d
    mov     [rdi + 48],       r11d
    mov     dword [rdi + 52], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 56], NVC3B5_DMA_2D_NP_FLUSH_REL1W ; 0x0000038E (STRICT NON_PIPELINED!)
    lea     rax, [rdi + 60]
    ret

; ace_pb_emit_flush_rel_iadd1(rdi = pb, rsi = peer_sem_va) -> rax = pb + 24 (6 dwords)
;   Separate DATA_TRANSFER_TYPE=NONE | FLUSH_EN | FLUSH_SYS | REL_1W | IADD 1
;   (4 method data dwords + 2 headers; matches uvm_volta_ce.c:72-95!).
;   Use in Gate-1 silicon verification to compare peer L2 visibility vs fused flush+rel!
ace_pb_emit_flush_rel_iadd1:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_SET_SEMAPHORE_A, 3)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax                       ; SET_SEMAPHORE_A
    mov     [rdi + 8],        esi                       ; SET_SEMAPHORE_B
    mov     dword [rdi + 12], 1                         ; PAYLOAD = 1
    mov     dword [rdi + 16], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 20], NVC3B5_DMA_NONE_FLUSH_IADD1 ; 0x000D400C
    lea     rax, [rdi + 24]
    ret

; ace_pb_emit_flush_rel_overwrite(rdi = pb, rsi = peer_sem_va, edx = payload) -> rax = pb + 24 (6 dwords)
;   Separate DATA_TRANSFER_TYPE=NONE | FLUSH_EN | FLUSH_SYS | REL_1W overwrite (0x0000000C).
ace_pb_emit_flush_rel_overwrite:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_SET_SEMAPHORE_A, 3)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax
    mov     [rdi + 8],        esi
    mov     [rdi + 12],       edx
    mov     dword [rdi + 16], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 20], NVC3B5_DMA_NONE_FLUSH_REL1W ; 0x0000000C
    lea     rax, [rdi + 24]
    ret

; ============================================================================
; ace_dma_1d_async(edi = rank, rsi = src_va, rdx = dst_va, ecx = bytes) -> rax = sem_seq
;   Non-blocking 1D copy submission on rank's dedicated Async CE (for Gate-1 G1-2
;   true concurrent bidirectional rank-0 + rank-1 bandwidth measurement!).
;   NOTE: Overwrites [ACE_PB_VA + 0..67]; wait via ace_wait_host_sem(rank, rax).
; ============================================================================
ace_dma_1d_async:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi                       ; rank
    call    ace_ctx_ptr
    mov     rbx, rax                        ; &g_async_ce[rank]
    mov     r13, [rbx + ACE_PB_VA]          ; pb start
    lea     r14, [r13 + ACE_HOST_SEM_OFF]   ; host sem
    inc     qword [rbx + ACE_SEM_SEQ]

    mov     rdi, r13
    call    ace_pb_emit_dma_1d_bare         ; rsi=src, rdx=dst, ecx=bytes -> rax=next_pb
    mov     rdi, rax
    mov     rsi, r14
    mov     rdx, [rbx + ACE_SEM_SEQ]
    call    ace_pb_emit_rel64_host          ; rax=end_pb

    sub     rax, r13
    shr     rax, 2
    mov     edi, r12d
    mov     rsi, r13
    mov     edx, eax
    call    ace_submit

    mov     rax, [rbx + ACE_SEM_SEQ]
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ace_wait_host_sem(edi = rank, rsi = target_seq) -> rax = 0 on OK (<0 timeout)
ace_wait_host_sem:
    call    ace_ctx_ptr
    mov     rdi, [rax + ACE_PB_VA]
    add     rdi, ACE_HOST_SEM_OFF
    jmp     gpu_wait_u64

; ============================================================================
; ace_dma_1d_sync(edi = rank, rsi = src_va, rdx = dst_va, ecx = bytes) -> rax = 0 on OK
;   Convenience synchronous 1D copy on rank's dedicated Async CE (for Gate-1!).
;   NOTE: Overwrites [ACE_PB_VA + 0..67]; for bidirectional BW use ace_dma_1d_async!
; ============================================================================
ace_dma_1d_sync:
    push    rbx
    mov     ebx, edi
    call    ace_dma_1d_async
    mov     edi, ebx
    mov     rsi, rax
    call    ace_wait_host_sem
    pop     rbx
    ret

%endif ; ASYNC_CE_NVRM_INC
