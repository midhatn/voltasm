; ============================================================================
; vision_engine.inc - Dual-V100 SM70 4-Pillar Vision Engine Orchestrator
;
;   Included at end of qwen38_engine.asm (after vision_runtime.inc).
;   Zero permanent VRAM overhead (0.00 MiB default):
;     - ViT weights pinned in Socket-0 GPU-mappable DDR4 (898 MiB, 0 MiB VRAM)
;     - Double-buffered COPY4 (NVC3B5 on g_async_ce[0]) into G_ACT_VA[0..64M]
;     - All ViT activations inside idle G_WF16_VA[0..176M] (<= 8,192 patches/pass)
;     - Zero-branch 3D mRoPE [11, 11, 10] materialized directly into G_ROPE_VA
;     - DDR4 SHA-256 visual embedding ring cache (< 1 ms repeat-turn hits)
;     - Layer 0 visual embedding splice via standalone k_embed + CTRL_PB_VIS_*
;     - 0.00 ns / 0 byte overhead when g_vis_n_images == 0 (text-only)
; ============================================================================
%ifndef VISION_ENGINE_INC
%define VISION_ENGINE_INC

; --- Reserved QMD tail pool inside G_QMD_VA (MAX_QMDS = 6144) ---
%define VIS_QMD_BASE_IDX        (MAX_QMDS - 128)        ; slots 6016..6143 (free!)

; --- Dedicated Pushbuffer offsets inside G_CTRL_VA (64 KiB sysmem) ---
%ifndef CTRL_PB_VIS_PF_OFF
%define CTRL_PB_VIS_PF_OFF      0x0380                  ; 8 dwords -> G_L0_NORM_QMD
%define CTRL_PB_VIS_B8_OFF      0x0400                  ; 8 dwords -> G_B8_L0_NORM_QMD
%endif
%define CTRL_PB_VIS_TMP_OFF     0x0480                  ; 8 dwords -> ephemeral ViT/mRoPE/embed QMD

; --- Dedicated Vision COPY4 offsets inside g_async_ce[0].ACE_PB_VA (64 KiB) ---
; (SP-TP uses +0x0000..+0x25D4 and host sem +0x8000; +0x4000/+0x4400/+0x8100 are 100% free!)
%define VIS_ACE_PB0_OFF         0x4000
%define VIS_ACE_PB1_OFF         0x4400
%define VIS_ACE_SEM_OFF         0x8100

; --- Static no_realloc G_WF16_VA (176 MiB = 0xB000000) ViT Scratch Layout (N_p <= 8,192) ---
%define VIS_XRES_OFF            0x0000000               ; 36 MiB: FP32 [N_p, 1152]
%define VIS_BUF1_OFF            0x2400000               ; 56 MiB: P_in / QKV_f16 / O_f16 / X_ln2 / FC2 / M_in / VisOut
%define VIS_BUF2_OFF            0x5C00000               ; 68 MiB: RGB24 / PatchOut / X_ln1 / QKV_planes(60M) / Proj / MLP_mid(68M) / M_mid / M_out_pre
%define VIS_META_BASE_OFF       0xAC00000               ;  4 MiB metadata & RoPE/THW tail (ends 0xB000000)
%define VIS_ST_NP_OFF           0xAC00000               ; 256 B: state_va with [+16]=N_p
%define VIS_ST_NM_OFF           0xAC00100               ; 256 B: state_va with [+16]=N_m
%define VIS_COS1D_OFF           0xAC01000               ; 108 KiB (<=124 KiB slot): [1536, 18] f32 2D-RoPE cos
%define VIS_SIN1D_OFF           0xAC20000               ; 108 KiB (<=124 KiB slot): [1536, 18] f32 2D-RoPE sin
%define VIS_POSHW_OFF           0xAC40000               ; 64 KiB: [8192, 2] u32 (py, px)
%define VIS_THW_OFF             0xAC80000               ; 3 MiB: [262144, 3] u32 mRoPE THW

%define VIS_MAX_IMAGES          64
%define VIS_PASS_PATCH_CAP      8192
%define VIS_SINGLE_MAX_PIXELS   (VIS_PASS_PATCH_CAP * 256)      ; 2,097,152 px = 8,192 patches
%define VIS_MAX_INPUT_PIXELS    ((VIS_META_BASE_OFF - VIS_BUF2_OFF) / 3) ; 27,962,026 px (<= 80 MiB BUF2)
%define VIS_XFER_BYTES          (4 << 20)               ; 4 MiB GPU-mappable sysmem transfer staging
%define VIS_ROPE2D_MAX_POS      1536                    ; covers 200:1 legal aspect (max 1280)

; Per-image host descriptor (128 bytes)
%define VI_FILE_PTR             0                       ; u64 mmap base
%define VI_FILE_LEN             8                       ; u64 mmap bytes
%define VI_RGB_PTR              16                      ; u64 raw RGB24 pointer
%define VI_RGB_LEN              24                      ; u64 raw RGB24 bytes
%define VI_W_IN                 32                      ; u32
%define VI_H_IN                 36                      ; u32
%define VI_STRIDE               40                      ; u32
%define VI_W_OUT                44                      ; u32
%define VI_H_OUT                48                      ; u32
%define VI_W_M                  52                      ; u32 (w_out / 32)
%define VI_H_M                  56                      ; u32 (h_out / 32)
%define VI_N_M                  60                      ; u32 (w_m * h_m)
%define VI_N_P                  64                      ; u32 (n_m * 4)
%define VI_PAD0                 68                      ; u32
%define VI_EMB_PTR              72                      ; u64 host pointer to [N_m, 5120] FP16 in cache ring
%define VI_SHA256               80                      ; u8[32] SHA-256 of raw RGB24
%define VI_SIZE                 128

; Exported symbols for main.asm and dflash2_runtime.inc
global g_vis_mmproj_path, g_vis_dump_emb_path
global g_vis_max_pixels, g_vis_max_patches, g_vis_inited
global g_vis_n_images, g_vis_img_paths, g_vis_img_nm
global g_vis_mem_ptrs, g_vis_mem_lens
global g_vis_active, g_vis_rope_dirty, g_vis_rope_delta, g_vis_prompt_len
global g_vis_thw_host, g_vis_rope1d_host
global g_vis_last_ns, g_vis_last_hits, g_vis_last_patches, g_vis_last_merged
global q38_vision_init, q38_vision_prepare_images, q38_vision_encode_all
global q38_vision_setup_mrope, q38_vision_restore_rope1d
global q38_vision_clear_request, q38_vision_get_hash_salt, _vis_mmap_ro
global vis_gpu_dma_h2d_chunked, vis_gpu_dma_d2h_chunked
global g_vis_xfer_va, g_vis_cache, g_vis_imgs, g_vis_readback_buf, g_vis_weights, g_dev, g_async_ce

section .rodata
align 8
d_vis_rope2d_theta:     dq 10000.0
d_vis_neg_2_36:         dq -0.05555555555555555         ; -2.0 / 36.0
f_vis_pos_max_idx:      dd 47.0                         ; pos_grid_side - 1

msg_vis_need_mmproj:    db "[ERR] --image requires --mmproj <mmproj.gguf> for GGUF models", 10, 0
msg_vis_alloc_fail:     db "[ERR] Vision pinned host arena allocation failed", 10, 0
msg_vis_load_fail:      db "[ERR] Failed to load vision weights (rc=", 0
msg_vis_incomplete:     db "[ERR] Incomplete/invalid vision weights (tensors=", 0
msg_vis_incomp2:        db ", blocks_mask=", 0
msg_vis_dump_fail:      db "[ERR] Failed to open/write --dump-vision-emb file", 10, 0
msg_vis_load_ok1:       db "[Vision] Loaded ", 0
msg_vis_load_ok2:       db " visual tensors into Socket-0 pinned DDR4 (0.00 MiB VRAM)", 10, 0
msg_vis_img_fail:       db "[ERR] Failed to load/parse PPM P6 image (rc=", 0
msg_vis_patch_lim:      db "[ERR] Total image patches exceed --vision-max-patches limit", 10, 0
msg_vis_single_lim:     db "[ERR] Single image exceeds 8192-patch (1080p) scratch cap", 10, 0
msg_vis_mrope_fail:     db "[ERR] vis_plan_mrope_3d failed (token/grid mismatch, rc=", 0
msg_vis_ce_tout:        db "[ERR] Vision COPY4 DMA timeout!", 10, 0
msg_vis_gpu_tout:       db "[ERR] Vision GPU compute timeout!", 10, 0
msg_vis_rparen_nl:      db ")", 10, 0

section .bss
alignb 64
g_vis_mmproj_path:      resq 1
g_vis_dump_emb_path:    resq 1
g_vis_max_pixels:       resd 1
g_vis_max_patches:      resd 1
g_vis_mem_ptrs:         resq VIS_MAX_IMAGES
g_vis_mem_lens:         resq VIS_MAX_IMAGES
g_vis_n_images:         resd 1
g_vis_inited:           resd 1
g_vis_active:           resd 1
g_vis_rope_dirty:       resd 1
g_vis_rope_delta:       resd 1
g_vis_prompt_len:       resd 1
g_vis_last_hits:        resd 1
g_vis_last_patches:     resd 1
g_vis_last_merged:      resd 1
g_vis_chunk_spliced:    resd 1
g_vis_last_ns:          resq 1
g_vis_ce_seq:           resq 1
g_vis_xfer_va:          resq 1
g_vis_thw_host:         resq 1
g_vis_rope1d_host:      resq 1
g_vis_pos_emb_ptr:      resq 1                          ; u64[262144] host ptr per prompt pos (0=text)
g_vis_readback_buf:     resq 1                          ; 24 MiB host readback staging for cache_put
g_vis_img_paths:        resq VIS_MAX_IMAGES
g_vis_img_nm:           resd VIS_MAX_IMAGES
alignb 16
g_vis_img_grids:        resb (VIS_MAX_IMAGES * VGT_SIZE)
alignb 64
g_vis_imgs:             resb (VIS_MAX_IMAGES * VI_SIZE)
alignb 64
g_vis_weights:          resb VW_SIZE
alignb 64
g_vis_cache:            resb VEC_SIZE
alignb 64
g_vis_plan:             resb VSP_SIZE
alignb 64
g_vis_inv_freq2d:       resq 18
g_vis_cos1d_host:       resd (VIS_ROPE2D_MAX_POS * 18)  ; 72 KiB
g_vis_sin1d_host:       resd (VIS_ROPE2D_MAX_POS * 18)  ; 72 KiB
alignb 64
g_vis_poshw_host:       resd (VIS_PASS_PATCH_CAP * 2)   ; 64 KiB
alignb 64
g_vis_state_tmp:        resd 64                         ; 256 B scratch state upload

section .text

; ----------------------------------------------------------------------------
; Internal helper: vis_print_neg_rc(rdi = prefix_str, esi = rc)
; ----------------------------------------------------------------------------
vis_print_err_rc:
    push    rbx
    mov     ebx, esi
    call    sys_write_str
    mov     eax, ebx
    neg     eax
    mov     edi, eax
    call    sys_print_u64
    lea     rdi, [rel msg_vis_rparen_nl]
    call    sys_write_str
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_precomp_rope2d_1d()
;   Precomputes cos1d/sin1d[1024, 18] with theta = 10000.0, rot_dim = 36 (head_dim=72/2).
; ----------------------------------------------------------------------------
vis_precomp_rope2d_1d:
    push    rbx
    push    rbp
    sub     rsp, 24

    movsd   xmm0, [rel d_vis_rope2d_theta]
    call    log_f64
    movsd   [rsp + 0], xmm0                             ; ln(10000.0)

    xor     ebx, ebx
.r2d_if:
    cvtsi2sd xmm0, ebx
    mulsd   xmm0, [rel d_vis_neg_2_36]
    mulsd   xmm0, [rsp + 0]
    call    exp_f64
    lea     rax, [rel g_vis_inv_freq2d]
    movsd   [rax + rbx*8], xmm0
    inc     ebx
    cmp     ebx, 18
    jl      .r2d_if

    xor     ebx, ebx                                    ; pos = 0..1023
.r2d_pos:
    xor     ebp, ebp                                    ; k = 0..17
.r2d_k:
    cvtsi2sd xmm0, ebx
    lea     rax, [rel g_vis_inv_freq2d]
    mulsd   xmm0, [rax + rbp*8]
    movsd   [rsp + 8], xmm0
    fld     qword [rsp + 8]
    fsincos                                             ; st0=cos, st1=sin
    mov     rax, rbx
    imul    rax, 18
    add     rax, rbp
    lea     rcx, [rel g_vis_cos1d_host]
    lea     rdx, [rel g_vis_sin1d_host]
    fstp    dword [rcx + rax*4]
    fstp    dword [rdx + rax*4]
    inc     ebp
    cmp     ebp, 18
    jl      .r2d_k
    inc     ebx
    cmp     ebx, VIS_ROPE2D_MAX_POS
    jl      .r2d_pos

    add     rsp, 24
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_build_static_pb(rdi = pb_ptr, rsi = first_qmd_va)
;   Builds standard 8-dword Compute pushbuffer with L1/Tex/Const/SKED cache inv.
; ----------------------------------------------------------------------------
vis_build_static_pb:
    mov     dword [rdi + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [rdi + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [rdi + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [rdi + 12], 0
    mov     dword [rdi + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, rsi
    shr     rax, 8
    mov     [rdi + 20], eax
    mov     dword [rdi + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [rdi + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_gpu_dma_h2d_chunked(edi = rank, rsi = gpu_dst_va, rdx = host_src, rcx = n_bytes)
;   Copies host_src -> gpu_dst_va in <= 4 MiB chunks via g_vis_xfer_va.
; ----------------------------------------------------------------------------
vis_gpu_dma_h2d_chunked:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                                   ; rank
    mov     r13, rsi                                    ; gpu_dst
    mov     r14, rdx                                    ; host_src
    mov     rbx, rcx                                    ; remaining
    mov     edi, r12d
    call    gpu_set_active
.h2d_lp:
    test    rbx, rbx
    jz      .h2d_done
    mov     rbp, rbx
    cmp     rbp, VIS_XFER_BYTES
    jbe     .h2d_sz
    mov     rbp, VIS_XFER_BYTES
.h2d_sz:
    mov     rdi, [rel g_vis_xfer_va]
    mov     rsi, r14
    mov     rdx, rbp
    call    _vis_memcpy
    sfence
    mov     rdi, r13
    mov     rsi, [rel g_vis_xfer_va]
    mov     rdx, rbp
    call    gpu_dma_copy
    test    rax, rax
    jnz     .h2d_err
    add     r13, rbp
    add     r14, rbp
    sub     rbx, rbp
    jmp     .h2d_lp
.h2d_done:
    xor     eax, eax
    jmp     .h2d_ret
.h2d_err:
    mov     rax, -1
.h2d_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_gpu_dma_d2h_chunked(edi = rank, rsi = host_dst, rdx = gpu_src_va, rcx = n_bytes)
;   Copies gpu_src_va -> host_dst in <= 4 MiB chunks via g_vis_xfer_va.
;   Returns rax = 0 on full success, -1 immediately if any chunk's gpu_dma_copy fails.
; ----------------------------------------------------------------------------
vis_gpu_dma_d2h_chunked:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                                   ; rank
    mov     r13, rsi                                    ; host_dst
    mov     r14, rdx                                    ; gpu_src
    mov     rbx, rcx                                    ; remaining
    mov     edi, r12d
    call    gpu_set_active
.d2h_lp:
    test    rbx, rbx
    jz      .d2h_done
    mov     rbp, rbx
    cmp     rbp, VIS_XFER_BYTES
    jbe     .d2h_sz
    mov     rbp, VIS_XFER_BYTES
.d2h_sz:
    mov     rdi, [rel g_vis_xfer_va]
    mov     rsi, r14
    mov     rdx, rbp
    call    gpu_dma_copy
    test    rax, rax
    jnz     .d2h_err
    lfence
    mov     rdi, r13
    mov     rsi, [rel g_vis_xfer_va]
    mov     rdx, rbp
    call    _vis_memcpy
    add     r13, rbp
    add     r14, rbp
    sub     rbx, rbp
    jmp     .d2h_lp
.d2h_done:
    xor     eax, eax
    jmp     .d2h_ret
.d2h_err:
    mov     rax, -1
.d2h_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_copy4_async(rdi = src_va, rsi = dst_va, edx = n_bytes, ecx = slot_bit) -> rax = seq
;   Non-blocking 1D DMA on GPU 0 dedicated Async Copy Engine (g_async_ce[0], NVC3B5).
;   Overlaps 100% asynchronously behind GPU 0 Compute with 0% SM contention!
; ----------------------------------------------------------------------------
vis_copy4_async:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                                    ; src_va
    mov     r13, rsi                                    ; dst_va
    mov     r14d, edx                                   ; n_bytes
    mov     r15d, ecx                                   ; slot_bit (0 or 1)

    lea     rbx, [rel g_async_ce]                       ; rank 0 async CE
    mov     rax, [rbx + ACE_PB_VA]
    lea     r8,  [rax + VIS_ACE_PB0_OFF]
    test    r15d, 1
    jz      .c4_pb_ok
    lea     r8,  [rax + VIS_ACE_PB1_OFF]
.c4_pb_ok:
    mov     r15, r8                                     ; pb start
    lea     rbx, [rax + VIS_ACE_SEM_OFF]                ; dedicated vision host sem VA

    inc     qword [rel g_vis_ce_seq]

    mov     rdi, r15
    mov     rsi, r12
    mov     rdx, r13
    mov     ecx, r14d
    call    ace_pb_emit_dma_1d_bare                     ; -> rax = next_pb

    mov     rdi, rax
    mov     rsi, rbx
    mov     edx, [rel g_vis_ce_seq]
    call    ace_pb_emit_flush_rel_overwrite             ; NVC3B5 NONE+FLUSH+REL_1W (strict HBM2/L2 visibility!)

    sfence
    sub     rax, r15
    shr     rax, 2                                      ; n_dwords
    xor     edi, edi                                    ; rank 0
    mov     rsi, r15
    mov     edx, eax
    call    ace_submit

    mov     rax, [rel g_vis_ce_seq]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_copy4_wait(rdi = target_seq) -> rax = 0 OK, <0 timeout
; ----------------------------------------------------------------------------
vis_copy4_wait:
    mov     rsi, rdi
    lea     rax, [rel g_async_ce]
    mov     rdi, [rax + ACE_PB_VA]
    add     rdi, VIS_ACE_SEM_OFF
    call    gpu_wait_u64
    test    rax, rax
    jns     .c4w_ok
    lea     rdi, [rel msg_vis_ce_tout]
    call    sys_write_str
    mov     rax, -1
    ret
.c4w_ok:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_emit_qmd(
;     r12 = dev_ptr,
;     edi = slot_idx,
;     rsi = kern_sym,
;     edx = grid_x,
;     ecx = grid_y,
;     r8d = grid_z,
;     r9d = block_x,
;     [rsp+8]  = regs,
;     [rsp+16] = smem,
;     [rsp+24] = chain_prev (0 = head QMD + SYSMEMBAR, 1 = link prev slot -> this)
; ) -> rax = qmd_ptr, rdx = cbuf0_ptr
;   Explicitly supports grid_z != 1 (required by K1, K2, K8 mode=0!) and zeroes
;   cbuf0[0x160..0x1ff] so zero stale parameters ever leak between dispatches.
; ----------------------------------------------------------------------------
vis_emit_qmd:
    push    rbx
    push    rbp
    push    r13
    push    r14
    push    r15
    ; 5 pushes (40 B) + retaddr (8 B) => arg7=[rsp+48]=regs, arg8=[rsp+56]=smem, arg9=[rsp+64]=chain_prev
    mov     ebx, edi                                    ; slot_idx
    mov     r13d, edx                                   ; grid_x
    mov     r14d, ecx                                   ; grid_y
    mov     r15d, r8d                                   ; grid_z
    mov     ebp, r9d                                    ; block_x

    shl     rbx, 10                                     ; * QSLOT_STRIDE (0x400)
    add     rbx, [r12 + G_QMD_VA]                       ; rbx = qmd_ptr

    ; Compute prog_va = dev.prog_va + (kern_sym - sass_kernels_start)
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]

    mov     rdi, rbx                                    ; qmd_ptr
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]                 ; cbuf0_ptr
    mov     r8d, [rsp + 48]                             ; regs
    mov     r9d, [rsp + 56]                             ; smem
    call    gpu_fill_qmd_base

    ; 64KB SMEM / 64KB L1 carveout (0x11) on Volta (matches emit_qmd)
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax

    mov     [rbx + 12*4], r13d                          ; grid_x
    mov     [rbx + 13*4], r14d                          ; grid_y
    mov     [rbx + 14*4], r15d                          ; grid_z
    mov     eax, ebp
    shl     eax, 16
    or      eax, QMD_VERSION_V02_02
    mov     [rbx + 18*4], eax                           ; block_x | QMDv02_02

    ; Link previous QMD -> this QMD OR set SYSMEMBAR on head QMD
    cmp     dword [rsp + 64], 0
    je      .veq_head
    lea     rcx, [rbx - QSLOT_STRIDE]
    mov     rax, rbx
    shr     rax, 8
    mov     [rcx + QMD_DEP0_PTR_OFF], eax
    or      dword [rcx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK
    jmp     .veq_zero_cb
.veq_head:
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR
.veq_zero_cb:
    ; Zero cbuf0[0x160..0x1ff] (160 B = 20 qwords) cleanly in BAR1 WC
    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    xor     eax, eax
    mov     ecx, 20
    lea     rdi, [rdx + 0x160]
.veq_zlp:
    mov     [rdi], rax
    add     rdi, 8
    dec     ecx
    jnz     .veq_zlp

%ifndef DIA_I8G64_V2_C0
%define DIA_I8G64_V2_C0         0x2e8
%endif
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rdx + DIA_I8G64_V2_C0], ecx

    mov     rax, rbx                                    ; qmd_ptr
    ; rdx = cbuf0_ptr
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_submit_qmd_chain_wait(r12 = dev_ptr, edi = rank, esi = head_slot, edx = tail_slot)
;   -> eax = 0 OK, -1 timeout
; ----------------------------------------------------------------------------
vis_submit_qmd_chain_wait:
    push    rbx
    push    r13
    push    r14
    mov     r13d, edi                                   ; rank
    mov     eax, esi
    shl     rax, 10
    add     rax, [r12 + G_QMD_VA]
    mov     r14, rax                                    ; head_qmd
    mov     eax, edx
    shl     rax, 10
    add     rax, [r12 + G_QMD_VA]
    mov     rbx, rax                                    ; tail_qmd

    ; Wire RELEASE0 (1W) on tail_qmd -> [ctrl + CTRL_SEM_OFF]
    inc     qword [r12 + G_SEM_SEQ]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rbx + 4*4], QMD_DW4_REL0_EN
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], ecx
    mov     rax, [r12 + G_SEM_SEQ]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax

    ; Flush WC buffers + BAR1 readback fence
    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    ; Build 8-dword pushbuffer at [ctrl + CTRL_PB_VIS_TMP_OFF]
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_PB_VIS_TMP_OFF
    mov     rsi, r14
    call    vis_build_static_pb
    sfence

    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_PB_VIS_TMP_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .vsc_ok
    lea     rdi, [rel msg_vis_gpu_tout]
    call    sys_write_str
    mov     eax, -1
    jmp     .vsc_ret
.vsc_ok:
    xor     eax, eax
.vsc_ret:
    pop     r14
    pop     r13
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_emit_gemm_f16(
;     r12 = dev_ptr,
;     edi = slot_idx,
;     esi = chain_prev,
;     rdx = Y_va,
;     rcx = W_va,
;     r8  = X_va,
;     r9  = state_va,
;     [rsp+8]  = M (u32, multiple of 128),
;     [rsp+16] = K (u32, multiple of 32),
;     [rsp+24] = B (u32, actual token/patch count)
; )
;   Reuses existing HMMA.884.F32.F32 FP16 GEMM kernels with out_flag=2 (FP16 out):
;     - B <= 256: k_gemm_f16_128x128_4w_sm70    (swizzle_xy=0, gx=M/128, gy=ceil(B/128), bx=128, smem=0x8000)
;     - B >  256: k_gemm_f16_256x128_8w_dp_sm70 (swizzle_xy=1, gx=ceil(B/256), gy=M/128, bx=256, smem=0xC400)
; ----------------------------------------------------------------------------
vis_emit_gemm_f16:
    push    rbx
    push    rbp
    push    r13
    push    r14
    push    r15
    ; 5 pushes (40 B) + ret (8 B) => M=[rsp+48], K=[rsp+56], B=[rsp+64]
    mov     r13, rdx                                    ; Y_va
    mov     r14, rcx                                    ; W_va
    mov     r15, r8                                     ; X_va
    mov     rbx, r9                                     ; state_va
    mov     ebp, esi                                    ; chain_prev

    mov     eax, [rsp + 64]                             ; B
    cmp     eax, 256
    ja      .vg_use256

    ; --- B <= 256: k_gemm_f16_128x128_4w_sm70 ---
    mov     edx, [rsp + 48]                             ; M
    shr     edx, 7                                      ; grid_x = M / 128
    lea     ecx, [eax + 127]
    shr     ecx, 7                                      ; grid_y = ceil(B / 128)
    lea     rsi, [rel k_gemm_f16_128x128_4w_sm70]
    mov     r8d, 1                                      ; grid_z
    mov     r9d, 128                                    ; block_x
    push    rbp                                         ; chain_prev
    push    qword 0x8000                                ; smem
    push    qword 255                                   ; regs
    call    vis_emit_qmd
    add     rsp, 24
    ; rdx = cbuf0_ptr
    mov     [rdx + 0x160], r13                          ; Y_va
    mov     [rdx + 0x168], r14                          ; W_va
    mov     [rdx + 0x170], r15                          ; X_va
    mov     [rdx + 0x178], rbx                          ; state_va
    mov     eax, [rsp + 48]
    mov     [rdx + 0x180], eax                          ; M
    mov     eax, [rsp + 56]
    mov     [rdx + 0x184], eax                          ; K
    shl     eax, 1
    mov     [rdx + 0x188], eax                          ; ldW_bytes = K * 2
    mov     dword [rdx + 0x18c], 2                      ; out_flag = 2 (FP16 output!)
    mov     dword [rdx + 0x190], 0                      ; ldY = M
    mov     dword [rdx + 0x194], 0                      ; swizzle_xy = 0
    jmp     .vg_ret

.vg_use256:
    ; --- B > 256: k_gemm_f16_256x128_8w_dp_sm70 ---
    lea     edx, [eax + 255]
    shr     edx, 8                                      ; grid_x = ceil(B / 256)
    mov     ecx, [rsp + 48]
    shr     ecx, 7                                      ; grid_y = M / 128
    lea     rsi, [rel k_gemm_f16_256x128_8w_dp_sm70]
    mov     r8d, 1                                      ; grid_z
    mov     r9d, 256                                    ; block_x
    push    rbp                                         ; chain_prev
    push    qword 0xC400                                ; smem
    push    qword 255                                   ; regs
    call    vis_emit_qmd
    add     rsp, 24
    ; rdx = cbuf0_ptr (0x1b0, 0x1b4, 0x1cc, 0x1e4 already zeroed by vis_emit_qmd!)
    mov     [rdx + 0x160], r13                          ; Y0_va
    mov     [rdx + 0x168], r14                          ; W0_va
    mov     [rdx + 0x170], r15                          ; X_va
    mov     [rdx + 0x178], rbx                          ; state_va
    mov     eax, [rsp + 48]
    mov     [rdx + 0x180], eax                          ; M_total
    mov     eax, [rsp + 56]
    mov     [rdx + 0x184], eax                          ; K
    shl     eax, 1
    mov     [rdx + 0x188], eax                          ; ldX_bytes = K * 2
    mov     dword [rdx + 0x18c], 2                      ; out_flag = 2 (FP16 output!)
    mov     dword [rdx + 0x190], 0                      ; ldY0 = M_total
    mov     dword [rdx + 0x194], 1                      ; swizzle_xy = 1
.vg_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_vision_init() -> rax = 0 OK, <0 fail
;   Called at end of q38_engine_init.
;   NO-OP (0 bytes, 0 ViT weights loaded, 0 ns) when g_vis_n_images == 0!
; ----------------------------------------------------------------------------
q38_vision_init:
    cmp     dword [rel g_vis_n_images], 0
    jne     .vi_do
    cmp     qword [rel g_vis_mmproj_path], 0
    jne     .vi_do
    cmp     dword [rel g_serve_mode], 0
    je      .vi_noop
    cmp     qword [rel g_vfp6_dir], 0
    jne     .vi_do
.vi_noop:
    xor     eax, eax
    ret
.vi_do:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                                     ; [rsp+0]=nodemask, [rsp+8]=weights_path

    ; Resolve weights path: explicit --mmproj OR Diamond model dir
    mov     rax, [rel g_vis_mmproj_path]
    test    rax, rax
    jnz     .vi_has_path
    mov     rax, [rel g_vfp6_dir]
    test    rax, rax
    jnz     .vi_has_path
    lea     rdi, [rel msg_vis_need_mmproj]
    call    sys_write_str
    mov     rax, -1
    jmp     .vi_ret
.vi_has_path:
    mov     [rsp + 8], rax

    ; Zero g_vis_weights struct
    lea     rdi, [rel g_vis_weights]
    mov     esi, VW_SIZE
    call    _vis_memset_zero

    ; Allocate Socket-0 NUMA-pinned GPU-mappable DDR4 arena (898 MiB, 0.00 MiB VRAM!)
    xor     edi, edi
    call    gpu_set_active
    mov     r12, VIS_ARENA_TOTAL_BYTES
    add     r12, 0x1fffff
    and     r12, ~0x1fffff                              ; 2 MiB aligned = 898 MiB

    mov     qword [rsp + 0], 1                          ; Node 0 bitmask
    mov     eax, 238                                    ; SYS_set_mempolicy
    mov     edi, 2                                      ; MPOL_BIND
    mov     rsi, rsp
    mov     edx, 64
    syscall

    mov     rdi, r12
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED)
    call    gpu_alloc
    mov     r13, rax                                    ; pinned GPU-mappable host VA

    mov     eax, 238                                    ; SYS_set_mempolicy
    xor     edi, edi                                    ; MPOL_DEFAULT
    xor     esi, esi
    xor     edx, edx
    syscall

    test    r13, r13
    jnz     .vi_arena_ok
    lea     rdi, [rel msg_vis_alloc_fail]
    call    sys_write_str
    mov     rax, -1
    jmp     .vi_ret
.vi_arena_ok:
    ; Zero arena cleanly so all padded weight/bias columns are deterministic 0.0
    cld
    mov     rdi, r13
    xor     eax, eax
    mov     rcx, r12
    shr     rcx, 3
    rep     stosq

    ; Pre-populate VisWeights arena handle so vis_load_auto writes directly into GPU-mappable DDR4
    lea     rbx, [rel g_vis_weights]
    mov     [rbx + VW_PTR], r13
    mov     [rbx + VW_MAPPED_BYTES], r12
    mov     dword [rbx + VW_NUMA_BOUND], 1
    mov     dword [rbx + VW_NUM_BLOCKS], VIS_NUM_BLOCKS
    mov     dword [rbx + VW_HIDDEN_SIZE], VIS_D_V
    mov     dword [rbx + VW_INTERM_SIZE], VIS_F_V_REAL
    mov     dword [rbx + VW_OUT_HIDDEN_SIZE], VIS_OUT_DIM
    mov     qword [rbx + VW_ARENA_BYTES], VIS_ARENA_TOTAL_BYTES

    ; Load all 333/334 visual tensors from Diamond safetensors OR mmproj GGUF!
    mov     rdi, rbx
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    vis_load_auto
    test    eax, eax
    jz      .vi_chk_complete
    ; In --serve auto-detect mode (no explicit --image or --mmproj), allow text-only Diamond dirs cleanly
    cmp     dword [rel g_vis_n_images], 0
    jne     .vi_load_err
    cmp     qword [rel g_vis_mmproj_path], 0
    jne     .vi_load_err
    cmp     dword [rel g_serve_mode], 0
    je      .vi_load_err
    xor     eax, eax
    jmp     .vi_ret
.vi_load_err:
    mov     esi, eax
    lea     rdi, [rel msg_vis_load_fail]
    call    vis_print_err_rc
    mov     rax, -1
    jmp     .vi_ret
.vi_chk_complete:
    ; Enforce per-slot completeness bitmask (all 9 mandatory global slots, temporal fold,
    ; and all 12 tensor kinds in each of the 27 blocks) rather than a raw total counter.
    mov     rdi, rbx
    call    vis_weights_is_complete
    cmp     eax, 1
    je      .vi_load_ok
.vi_incomp:
    ; Allow text-only Diamond dirs under --serve when neither --image nor --mmproj was given
    cmp     dword [rel g_vis_n_images], 0
    jne     .vi_incomp_err
    cmp     qword [rel g_vis_mmproj_path], 0
    jne     .vi_incomp_err
    cmp     dword [rel g_serve_mode], 0
    je      .vi_incomp_err
    xor     eax, eax
    jmp     .vi_ret
.vi_incomp_err:
    lea     rdi, [rel msg_vis_incomplete]
    call    sys_write_str
    mov     edi, [rbx + VW_TENSORS_LOADED]
    call    sys_print_u64
    lea     rdi, [rel msg_vis_incomp2]
    call    sys_write_str
    mov     edi, [rbx + VW_BLOCKS_MASK]
    call    sys_print_hex64
    lea     rdi, [rel msg_vis_rparen_nl]
    call    sys_write_str
    mov     rax, -1
    jmp     .vi_ret
.vi_load_ok:
    lea     rdi, [rel msg_vis_load_ok1]
    call    sys_write_str
    mov     edi, [rbx + VW_TENSORS_LOADED]
    call    sys_print_u64
    lea     rdi, [rel msg_vis_load_ok2]
    call    sys_write_str

    ; Allocate 4 MiB GPU-mappable sysmem transfer staging (0.00 MiB VRAM!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, VIS_XFER_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .vi_oom
    mov     [rel g_vis_xfer_va], rax

    ; Allocate host buffers via sys_mmap_anon (0.00 MiB VRAM!):
    ;   g_vis_thw_host (4 MiB), g_vis_pos_emb_ptr (2 MiB), g_vis_readback_buf (24 MiB)
    mov     rdi, (4 << 20)
    call    sys_mmap_anon
    test    rax, rax
    js      .vi_oom
    mov     [rel g_vis_thw_host], rax

    mov     rdi, (2 << 20)
    call    sys_mmap_anon
    test    rax, rax
    js      .vi_oom
    mov     [rel g_vis_pos_emb_ptr], rax

    mov     rdi, (24 << 20)
    call    sys_mmap_anon
    test    rax, rax
    js      .vi_oom
    mov     [rel g_vis_readback_buf], rax

    ; Initialize DDR4 SHA-256 visual embedding ring cache (2 GiB virtual, demand-paged; holds 64x 1080p = 1.28 GiB)
    lea     rdi, [rel g_vis_cache]
    mov     rsi, (2048 << 20)
    mov     edx, 1024
    call    vis_cache_init
    test    eax, eax
    jnz     .vi_oom

    ; Pre-build static CTRL_PB_VIS_PF_OFF and CTRL_PB_VIS_B8_OFF on BOTH GPUs!
    xor     r14d, r14d
.vi_pb_lp:
    mov     rax, r14
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_PB_VIS_PF_OFF
    mov     rsi, [r12 + G_L0_NORM_QMD]
    call    vis_build_static_pb
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_PB_VIS_B8_OFF
    mov     rsi, [r12 + G_B8_L0_NORM_QMD]
    call    vis_build_static_pb
    inc     r14d
    cmp     r14d, 2
    jl      .vi_pb_lp
    sfence

    ; Zero vision dedicated host semaphore inside g_async_ce[0].ACE_PB_VA
    lea     rax, [rel g_async_ce]
    mov     rax, [rax + ACE_PB_VA]
    mov     qword [rax + VIS_ACE_SEM_OFF], 0
    mov     qword [rel g_vis_ce_seq], 0

    ; Precompute 2D Vision RoPE 1D cos/sin tables
    call    vis_precomp_rope2d_1d

    mov     dword [rel g_vis_inited], 1
    xor     eax, eax
    jmp     .vi_ret
.vi_oom:
    lea     rdi, [rel msg_vis_alloc_fail]
    call    sys_write_str
    mov     rax, -1
.vi_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_vision_prepare_images() -> rax = 0 OK, <0 fail
;   Loads & validates all --image PPM P6 files, computes smart_resize, SHA-256,
;   enforces --vision-max-patches & 8192 single-image cap, fills g_vis_img_nm[].
; ----------------------------------------------------------------------------
q38_vision_prepare_images:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64                                     ; [rsp+0..31]=VisImageView, [rsp+32]=h_out, [rsp+36]=w_out

    xor     r12d, r12d                                  ; i = 0
    xor     r13d, r13d                                  ; total_patches = 0
    mov     r14d, [rel g_vis_n_images]
.vpi_lp:
    cmp     r12d, r14d
    jae     .vpi_done

    ; Descriptor ptr -> rbx = &g_vis_imgs[i]
    mov     rax, r12
    shl     rax, 7                                      ; * VI_SIZE (128)
    lea     rbx, [rel g_vis_imgs]
    add     rbx, rax

    ; mmap PPM file read-only
    ; Support in-memory PPM buffers (HTTP data: URI / crop_zoom) OR file paths (--image / local PPM)
    lea     rax, [rel g_vis_mem_ptrs]
    mov     rcx, [rax + r12*8]
    test    rcx, rcx
    jz      .vpi_mmap_file
    mov     [rbx + VI_FILE_PTR], rcx
    lea     rax, [rel g_vis_mem_lens]
    mov     rdx, [rax + r12*8]
    mov     [rbx + VI_FILE_LEN], rdx
    jmp     .vpi_mm_ok
.vpi_mmap_file:
    lea     rax, [rel g_vis_img_paths]
    mov     rdi, [rax + r12*8]
    lea     rsi, [rbx + VI_FILE_PTR]
    lea     rdx, [rbx + VI_FILE_LEN]
    call    _vis_mmap_ro
    test    eax, eax
    jz      .vpi_mm_ok
    mov     esi, eax
    lea     rdi, [rel msg_vis_img_fail]
    call    vis_print_err_rc
    mov     rax, -1
    jmp     .vpi_ret
.vpi_mm_ok:
    ; Parse PPM P6 header & bounds (raw input cap strictly bounded by VIS_BUF2 80 MiB = ~27.96 MP!)
    mov     rdi, [rbx + VI_FILE_PTR]
    mov     rsi, [rbx + VI_FILE_LEN]
    mov     edx, VIS_MAX_INPUT_PIXELS
    mov     rcx, rsp                                    ; &VisImageView
    call    vis_parse_ppm_p6
    test    eax, eax
    jz      .vpi_ppm_ok
    mov     esi, eax
    lea     rdi, [rel msg_vis_img_fail]
    call    vis_print_err_rc
    mov     rax, -1
    jmp     .vpi_ret
.vpi_ppm_ok:
    mov     rax, [rsp + VIV_PTR]
    mov     [rbx + VI_RGB_PTR], rax
    mov     rax, [rsp + VIV_N_BYTES]
    mov     [rbx + VI_RGB_LEN], rax
    mov     eax, [rsp + VIV_WIDTH]
    mov     [rbx + VI_W_IN], eax
    mov     eax, [rsp + VIV_HEIGHT]
    mov     [rbx + VI_H_IN], eax
    mov     eax, [rsp + VIV_STRIDE]
    mov     [rbx + VI_STRIDE], eax

    ; Compute Qwen3.5 smart_resize capped to single-image 8192-patch overview ceiling (2,097,152 px)
    ; so >1080p inputs (1440p / 4K / 6K) cleanly downscale via Pillow-exact bicubic!
    mov     ecx, [rel g_vis_max_pixels]
    test    ecx, ecx
    jz      .vpi_def_mp
    cmp     ecx, VIS_SINGLE_MAX_PIXELS
    jbe     .vpi_mp_ok
.vpi_def_mp:
    mov     ecx, VIS_SINGLE_MAX_PIXELS
.vpi_mp_ok:
    xor     edx, edx                                    ; default min_pixels = 65536
    cmp     ecx, 65536
    jae     .vpi_min_ok
    mov     edx, ecx                                    ; honor small --vision-max-pixels < 65536
.vpi_min_ok:
    mov     edi, [rbx + VI_H_IN]
    mov     esi, [rbx + VI_W_IN]
    lea     r8,  [rsp + 32]                             ; &h_out
    lea     r9,  [rsp + 36]                             ; &w_out
    call    vis_smart_resize
    test    eax, eax
    jz      .vpi_sr_ok
    mov     esi, eax
    lea     rdi, [rel msg_vis_img_fail]
    call    vis_print_err_rc
    mov     rax, -1
    jmp     .vpi_ret
.vpi_sr_ok:
    mov     eax, [rsp + 32]                             ; h_out
    mov     ecx, [rsp + 36]                             ; w_out
    mov     [rbx + VI_H_OUT], eax
    mov     [rbx + VI_W_OUT], ecx
    shr     eax, 5                                      ; h_m = h_out / 32
    shr     ecx, 5                                      ; w_m = w_out / 32
    mov     [rbx + VI_H_M], eax
    mov     [rbx + VI_W_M], ecx
    imul    edx, eax, 1
    imul    edx, ecx                                    ; n_m = h_m * w_m
    mov     [rbx + VI_N_M], edx
    lea     ebp, [edx * 4]                              ; n_p = n_m * 4
    mov     [rbx + VI_N_P], ebp

    ; Enforce single-image 8192-patch static G_WF16_VA scratch cap
    cmp     ebp, VIS_PASS_PATCH_CAP
    jbe     .vpi_sp_ok
    lea     rdi, [rel msg_vis_single_lim]
    call    sys_write_str
    mov     rax, -1
    jmp     .vpi_ret
.vpi_sp_ok:
    ; Enforce request-level --vision-max-patches admission cap
    add     r13d, ebp
    cmp     r13d, [rel g_vis_max_patches]
    jbe     .vpi_tp_ok
    lea     rdi, [rel msg_vis_patch_lim]
    call    sys_write_str
    mov     rax, -1
    jmp     .vpi_ret
.vpi_tp_ok:
    ; Export g_vis_img_nm[i] and g_vis_img_grids[i] = {1, h_m, w_m}
    lea     r8, [rel g_vis_img_nm]
    mov     [r8 + r12*4], edx
    mov     r8, r12
    imul    r8, VGT_SIZE
    lea     r9, [rel g_vis_img_grids]
    add     r9, r8
    mov     dword [r9 + VGT_T], 1
    mov     [r9 + VGT_H], eax
    mov     [r9 + VGT_W], ecx

    ; FIX2 (alesha-pro/llm.asm#151 40eb00d): Hash (w_in, h_in) into VI_SHA256:
    ;   VI_SHA256 = SHA256(SHA256(RGB24) || le32(w_in) || le32(h_in))
    ; Prevents identical-byte different-geometry (e.g. 250x260 vs 260x250) cache collisions!
    sub     rsp, 48
    mov     rdi, [rbx + VI_RGB_PTR]
    mov     rsi, [rbx + VI_RGB_LEN]
    mov     rdx, rsp
    call    vis_sha256
    mov     eax, [rbx + VI_W_IN]
    mov     [rsp + 32], eax
    mov     eax, [rbx + VI_H_IN]
    mov     [rsp + 36], eax
    mov     rdi, rsp
    mov     esi, 40
    lea     rdx, [rbx + VI_SHA256]
    call    vis_sha256
    add     rsp, 48

    inc     r12d
    jmp     .vpi_lp
.vpi_done:
    xor     eax, eax
.vpi_ret:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_vision_clear_request() - Reset per-request image slots (for --serve turns)
; ----------------------------------------------------------------------------
q38_vision_clear_request:
    push    rbx
    push    r12
    push    r13
    mov     r13d, [rel g_vis_n_images]
    xor     r12d, r12d
.vcr_lp:
    cmp     r12d, r13d
    jae     .vcr_dn
    mov     rax, r12
    shl     rax, 7
    lea     rbx, [rel g_vis_imgs]
    add     rbx, rax
    lea     rcx, [rel g_vis_mem_ptrs]
    cmp     qword [rcx + r12*8], 0
    jne     .vcr_nomun
    mov     rdi, [rbx + VI_FILE_PTR]
    test    rdi, rdi
    jz      .vcr_nomun
    mov     rsi, [rbx + VI_FILE_LEN]
    mov     eax, SYS_munmap
    syscall
.vcr_nomun:
    mov     qword [rbx + VI_FILE_PTR], 0
    mov     qword [rbx + VI_FILE_LEN], 0
    lea     rcx, [rel g_vis_mem_ptrs]
    mov     qword [rcx + r12*8], 0
    lea     rcx, [rel g_vis_mem_lens]
    mov     qword [rcx + r12*8], 0
    lea     rcx, [rel g_vis_img_paths]
    mov     qword [rcx + r12*8], 0
    inc     r12d
    jmp     .vcr_lp
.vcr_dn:
    mov     dword [rel g_vis_n_images], 0
    mov     dword [rel g_vis_active], 0
    mov     dword [rel g_vis_rope_delta], 0
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u64 q38_vision_get_hash_salt() -> rax = 64-bit cryptographic salt over all
;   prepared images' FIX2 SHA-256 digests (0 when g_vis_n_images == 0).
; ----------------------------------------------------------------------------
q38_vision_get_hash_salt:
    mov     ecx, [rel g_vis_n_images]
    test    ecx, ecx
    jz      .vhs_zero
    mov     rax, 0xcbf29ce484222325
    mov     r8,  0x00000100000001b3
    xor     edx, edx
.vhs_img:
    cmp     edx, ecx
    jae     .vhs_fin
    mov     r9, rdx
    shl     r9, 7
    lea     r10, [rel g_vis_imgs + VI_SHA256]
    add     r10, r9
    xor     r11d, r11d
.vhs_q:
    xor     rax, [r10 + r11*8]
    imul    rax, r8
    inc     r11d
    cmp     r11d, 4
    jb      .vhs_q
    inc     edx
    jmp     .vhs_img
.vhs_fin:
    test    rax, rax
    jnz     .vhs_ret
    mov     eax, 1
.vhs_ret:
    ret
.vhs_zero:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: vis_run_single_image_gpu0(edi = img_idx) -> rax = 0 OK, <0 fail
;   Executes the full 4-Pillar Pure-SASS Vision Encoder on GPU 0 for image edi:
;     - 0.00 MiB permanent VRAM: COPY4 streams Global + 27 blocks (overlapped
;       double-buffered across G_ACT_VA Slot 0 / Slot 1) + Merger Stage 1 + Stage 2
;     - Final [N_m, 5120] FP16 embeddings written to G_WF16_VA + VIS_BUF1_OFF
; ----------------------------------------------------------------------------

vis_run_single_image_gpu0:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack locals (80 B):
    ;   [rsp+0]  = g_wf16_va (GPU 0)
    ;   [rsp+8]  = g_act_va  (GPU 0)
    ;   [rsp+16] = qkv_plane_bytes (16 * N_p * 80 * 2)
    ;   [rsp+24] = next_ce_seq
    ;   [rsp+32] = cur_slot_va
    ;   [rsp+40] = block_idx (b = 0..26)
    ;   [rsp+48] = n_p (u32), [rsp+52] = n_m (u32)
    ;   [rsp+56] = h_m (u32), [rsp+60] = w_m (u32)
    ;   [rsp+64] = n_q_ctas (u32, ceil(N_p/64))
    sub     rsp, 80

    ; rbx = &g_vis_imgs[img_idx], r12 = &g_dev[0]
    mov     eax, edi
    shl     rax, 7
    lea     rbx, [rel g_vis_imgs]
    add     rbx, rax
    lea     r12, [rel g_dev]

    mov     rax, [r12 + G_WF16_VA]
    mov     [rsp + 0], rax                              ; wf16_va
    mov     rax, [r12 + G_ACT_VA]
    mov     [rsp + 8], rax                              ; act_va

    mov     eax, [rbx + VI_N_P]
    mov     [rsp + 48], eax
    mov     ecx, [rbx + VI_N_M]
    mov     [rsp + 52], ecx
    mov     edx, [rbx + VI_H_M]
    mov     [rsp + 56], edx
    mov     esi, [rbx + VI_W_M]
    mov     [rsp + 60], esi
    lea     edx, [eax + 63]
    shr     edx, 6
    mov     [rsp + 64], edx                             ; n_q_ctas = ceil(N_p / 64)

    ; qkv_plane_bytes = 16 * N_p * 80 * 2 = N_p * 2560
    imul    rax, rax, 2560
    mov     [rsp + 16], rax

    ; Plan COPY4 stream (30 descriptors, 0.00 MiB permanent VRAM)
    lea     rdi, [rel g_vis_weights]
    mov     esi, 1
    mov     edx, [rsp + 48]                             ; N_p
    mov     rcx, [rsp + 8]                              ; G_ACT_VA
    xor     r8d, r8d                                    ; flags = 0 (ephemeral streaming)
    lea     r9,  [rel g_vis_plan]
    call    vis_plan_copy4_stream
    test    eax, eax
    jnz     .vr_fail

    ; Build 2x2 merge-block order pos_hw_u32[N_p, 2] = (py, px) on host
    lea     r8,  [rel g_vis_poshw_host]
    mov     r9d, [rsp + 56]                             ; H_m
    mov     r10d, [rsp + 60]                            ; W_m
    xor     r13d, r13d                                  ; by = 0..H_m-1
    xor     r15d, r15d                                  ; patch_idx = 0
.vr_phw_y:
    cmp     r13d, r9d
    jae     .vr_phw_done
    xor     r14d, r14d                                  ; bx = 0..W_m-1
.vr_phw_x:
    cmp     r14d, r10d
    jae     .vr_phw_ynxt
    xor     ebp, ebp                                    ; bz = 0..3
.vr_phw_z:
    mov     eax, r13d
    shl     eax, 1
    mov     ecx, ebp
    shr     ecx, 1
    add     eax, ecx                                    ; py = by*2 + (bz>>1)
    mov     edx, r14d
    shl     edx, 1
    mov     ecx, ebp
    and     ecx, 1
    add     edx, ecx                                    ; px = bx*2 + (bz&1)
    mov     [r8 + r15*8 + 0], eax
    mov     [r8 + r15*8 + 4], edx
    inc     r15d
    inc     ebp
    cmp     ebp, 4
    jb      .vr_phw_z
    inc     r14d
    jmp     .vr_phw_x
.vr_phw_ynxt:
    inc     r13d
    jmp     .vr_phw_y
.vr_phw_done:

    ; Upload ST_NP ([+16]=N_p) and ST_NM ([+16]=N_m) to G_WF16_VA metadata tail
    lea     rdi, [rel g_vis_state_tmp]
    mov     esi, 256
    call    _vis_memset_zero
    mov     eax, [rsp + 48]
    mov     [rel g_vis_state_tmp + 16], eax
    xor     edi, edi
    mov     rsi, [rsp + 0]
    add     rsi, VIS_ST_NP_OFF
    lea     rdx, [rel g_vis_state_tmp]
    mov     ecx, 256
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vr_fail

    mov     eax, [rsp + 52]
    mov     [rel g_vis_state_tmp + 16], eax
    xor     edi, edi
    mov     rsi, [rsp + 0]
    add     rsi, VIS_ST_NM_OFF
    lea     rdx, [rel g_vis_state_tmp]
    mov     ecx, 256
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vr_fail

    ; Upload COS1D (72 KiB), SIN1D (72 KiB), POSHW (N_p * 8 B), and raw RGB24 -> BUF2
    xor     edi, edi
    mov     rsi, [rsp + 0]
    add     rsi, VIS_COS1D_OFF
    lea     rdx, [rel g_vis_cos1d_host]
    mov     ecx, (VIS_ROPE2D_MAX_POS * 18 * 4)
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vr_fail

    xor     edi, edi
    mov     rsi, [rsp + 0]
    add     rsi, VIS_SIN1D_OFF
    lea     rdx, [rel g_vis_sin1d_host]
    mov     ecx, (VIS_ROPE2D_MAX_POS * 18 * 4)
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vr_fail

    xor     edi, edi
    mov     rsi, [rsp + 0]
    add     rsi, VIS_POSHW_OFF
    lea     rdx, [rel g_vis_poshw_host]
    mov     ecx, [rsp + 48]
    shl     ecx, 3                                      ; N_p * 8 B
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vr_fail

    xor     edi, edi
    mov     rsi, [rsp + 0]
    add     rsi, VIS_BUF2_OFF
    mov     rdx, [rbx + VI_RGB_PTR]
    mov     rcx, [rbx + VI_RGB_LEN]
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vr_fail

    ; ========================================================================
    ; STAGE -1: Global Slice (Desc 0: patch_embed + pos_embed -> Slot 0)
    ; ========================================================================
    lea     r15, [rel g_vis_plan + VSP_DESCS_OFF]       ; &descs[0]
    mov     rdi, [r15 + VCD_HOST_SRC]
    mov     rsi, [r15 + VCD_GPU_DST]
    mov     edx, [r15 + VCD_N_BYTES]
    xor     ecx, ecx
    call    vis_copy4_async
    mov     rdi, rax
    call    vis_copy4_wait
    test    rax, rax
    js      .vr_fail

    ; Q0: k_vit_resize_patchify_sm70 (RGB24 BUF2 -> P_in FP16 BUF1)
    mov     edi, VIS_QMD_BASE_IDX
    lea     rsi, [rel k_vit_resize_patchify_sm70]
    mov     edx, [rsp + 60]                             ; W_m
    mov     ecx, [rsp + 56]                             ; H_m
    mov     r8d, 4                                      ; grid_z = 4
    mov     r9d, 256
    push    qword 0                                     ; head QMD
    push    qword 0                                     ; smem
    push    qword 64                                    ; regs (MaxR=R53 + Volta HW headroom)
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]
    lea     r9, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x160], r9                           ; out_f16 = BUF1
    lea     r9, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x168], r9                           ; rgb24_in = BUF2
    mov     eax, [rbx + VI_H_IN]
    mov     [rdx + 0x170], eax
    mov     eax, [rbx + VI_W_IN]
    mov     [rdx + 0x174], eax
    mov     eax, [rbx + VI_STRIDE]
    mov     [rdx + 0x178], eax
    mov     eax, [rsp + 56]
    mov     [rdx + 0x17c], eax                          ; H_m
    mov     eax, [rsp + 60]
    mov     [rdx + 0x180], eax                          ; W_m
    ; scale_y = (float)H_in / (float)H_out, scale_x = (float)W_in / (float)W_out
    mov     eax, [rbx + VI_H_IN]
    cvtsi2ss xmm0, eax
    mov     eax, [rbx + VI_H_OUT]
    cvtsi2ss xmm1, eax
    divss   xmm0, xmm1
    movss   [rdx + 0x184], xmm0
    mov     eax, [rbx + VI_W_IN]
    cvtsi2ss xmm0, eax
    mov     eax, [rbx + VI_W_OUT]
    cvtsi2ss xmm1, eax
    divss   xmm0, xmm1
    movss   [rdx + 0x188], xmm0
    mov     dword [rdx + 0x18c], 0                      ; flags=0 (Pillow u8 quant + 2x2 merge order)

    ; Q1: patch_embed GEMM [N_p, 768] x [1152, 768]^T -> BUF2 FP16
    mov     r8, [rsp + 0]                               ; wf16_va
    mov     r9, [rsp + 8]                               ; act_va (Slot 0)
    mov     edi, (VIS_QMD_BASE_IDX + 1)
    mov     esi, 1                                      ; chain_prev
    lea     rdx, [r8 + VIS_BUF2_OFF]                    ; Y = PatchOut
    lea     rcx, [r9 + VIS_OFF_PATCH_W]                 ; W = patch_w
    lea     r10, [r8 + VIS_BUF1_OFF]                    ; X = P_in
    lea     r11, [r8 + VIS_ST_NP_OFF]                   ; state = ST_NP
    mov     r8, r10
    mov     r9, r11
    mov     eax, [rsp + 48]
    push    rax                                         ; B = N_p
    push    qword 768                                   ; K = 768
    push    qword 1152                                  ; M = 1152
    call    vis_emit_gemm_f16
    add     rsp, 24

    ; Q2: k_vit_pos_interp_add_sm70 (PatchOut BUF2 + patch_bias + bilinear pos_embed -> X_RES FP32)
    mov     edi, (VIS_QMD_BASE_IDX + 2)
    lea     rsi, [rel k_vit_pos_interp_add_sm70]
    mov     edx, [rsp + 60]                             ; W_m
    mov     ecx, [rsp + 56]                             ; H_m
    mov     r8d, 4                                      ; grid_z = 4
    mov     r9d, 256
    push    qword 1                                     ; chain_prev
    push    qword 0                                     ; smem
    push    qword 56                                    ; regs (MaxR=R45 + Volta HW headroom)
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]                               ; wf16_va
    mov     r9, [rsp + 8]                               ; act_va (Slot 0)
    mov     qword [rdx + 0x160], 0                      ; out_f16 = NULL
    lea     r10, [r8 + VIS_XRES_OFF]
    mov     [rdx + 0x168], r10                          ; out_f32 = X_RES
    lea     r10, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x170], r10                          ; patch_in = BUF2
    lea     r10, [r9 + VIS_OFF_POS_EMBED]
    mov     [rdx + 0x178], r10                          ; pos_table_f32
    lea     r10, [r9 + VIS_OFF_PATCH_B]
    mov     [rdx + 0x180], r10                          ; patch_bias_f32
    mov     eax, [rsp + 56]
    mov     [rdx + 0x188], eax                          ; H_m
    mov     ecx, [rsp + 60]
    mov     [rdx + 0x18c], ecx                          ; W_m
    mov     dword [rdx + 0x190], VIS_D_V                ; 1152
    mov     dword [rdx + 0x194], VIS_POS_GRID_SIDE      ; 48
    ; scale_h = 47.0f / max(H_p - 1, 1), scale_w = 47.0f / max(W_p - 1, 1)
    shl     eax, 1                                      ; H_p = H_m * 2
    dec     eax
    cmp     eax, 1
    jge     .vr_sh_ok
    mov     eax, 1
.vr_sh_ok:
    movss   xmm0, [rel f_vis_pos_max_idx]
    cvtsi2ss xmm1, eax
    divss   xmm0, xmm1
    movss   [rdx + 0x198], xmm0
    shl     ecx, 1                                      ; W_p = W_m * 2
    dec     ecx
    cmp     ecx, 1
    jge     .vr_sw_ok
    mov     ecx, 1
.vr_sw_ok:
    movss   xmm0, [rel f_vis_pos_max_idx]
    cvtsi2ss xmm1, ecx
    divss   xmm0, xmm1
    movss   [rdx + 0x19c], xmm0
    mov     dword [rdx + 0x1a0], 1                      ; flags = 1 (in_f16=1, merge-block order)

    ; Submit & wait Global stage!
    xor     edi, edi
    mov     esi, VIS_QMD_BASE_IDX
    mov     edx, (VIS_QMD_BASE_IDX + 2)
    call    vis_submit_qmd_chain_wait
    test    eax, eax
    js      .vr_fail

    ; ========================================================================
    ; PRELOAD BLOCK 0 (Desc 1 -> Slot 0)
    ; ========================================================================
    lea     r15, [rel g_vis_plan + VSP_DESCS_OFF + VCD_SIZE] ; &descs[1]
    mov     rdi, [r15 + VCD_HOST_SRC]
    mov     rsi, [r15 + VCD_GPU_DST]
    mov     edx, [r15 + VCD_N_BYTES]
    xor     ecx, ecx
    call    vis_copy4_async
    mov     rdi, rax
    call    vis_copy4_wait
    test    rax, rax
    js      .vr_fail

    ; ========================================================================
    ; 27 ViT BLOCKS (b = 0..26) — Overlapped Double-Buffered COPY4 + Compute!
    ; ========================================================================
    mov     qword [rsp + 40], 0                         ; b = 0
.vr_blk_lp:
    mov     r14, [rsp + 40]                             ; b
    cmp     r14, VIS_NUM_BLOCKS
    jae     .vr_blks_done

    ; cur_slot_va = G_ACT_VA + ((b & 1) ? 32 MiB : 0)
    mov     rax, [rsp + 8]
    test    r14d, 1
    jz      .vr_cur0
    add     rax, VIS_SLOT_STRIDE_BYTES
.vr_cur0:
    mov     [rsp + 32], rax

    ; Async prefetch Block b+1 (Desc b+2) into opposite ping-pong slot!
    lea     rcx, [r14 + 1]
    cmp     rcx, VIS_NUM_BLOCKS
    jae     .vr_no_pref
    lea     rax, [r14 + 2]
    shl     rax, 5                                      ; * VCD_SIZE (32)
    lea     r15, [rel g_vis_plan + VSP_DESCS_OFF]
    add     r15, rax
    mov     rdi, [r15 + VCD_HOST_SRC]
    mov     rsi, [r15 + VCD_GPU_DST]
    mov     edx, [r15 + VCD_N_BYTES]
    mov     ecx, [r15 + VCD_SLOT]
    call    vis_copy4_async
    mov     [rsp + 24], rax                             ; next_ce_seq
.vr_no_pref:

    ; --- Q0: norm1 (X_RES FP32 -> BUF2 FP16) ---
    mov     edi, (VIS_QMD_BASE_IDX + 0)
    lea     rsi, [rel k_vit_layernorm_f16_sm70]
    mov     edx, [rsp + 48]                             ; N_p
    mov     ecx, 1
    mov     r8d, 1
    mov     r9d, 256
    push    qword 0                                     ; head
    push    qword 64                                    ; smem
    push    qword 48                                    ; regs (MaxR=R41 + Volta HW headroom)
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]                               ; wf16
    mov     r9, [rsp + 32]                              ; cur_slot
    lea     r10, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x160], r10                          ; out_f16 = BUF2
    lea     r10, [r8 + VIS_XRES_OFF]
    mov     [rdx + 0x168], r10                          ; x = X_RES
    lea     r10, [r9 + VIS_BLK_NORM1_W]
    mov     [rdx + 0x170], r10
    lea     r10, [r9 + VIS_BLK_NORM1_B]
    mov     [rdx + 0x178], r10
    mov     eax, [rsp + 48]
    mov     [rdx + 0x198], eax                          ; N_p
    mov     dword [rdx + 0x19c], VIS_D_V                ; 1152
    mov     dword [rdx + 0x1a0], 0                      ; eps -> 1e-6
    mov     dword [rdx + 0x1a4], 0                      ; flags = 0 (FP32 in, standard LN)

    ; --- Q1: qkv GEMM [N_p, 1152] x [3584, 1152]^T -> BUF1 FP16 ---
    mov     r10, [rsp + 0]
    mov     r11, [rsp + 32]
    mov     edi, (VIS_QMD_BASE_IDX + 1)
    mov     esi, 1
    lea     rdx, [r10 + VIS_BUF1_OFF]                   ; Y = QKV_f16
    lea     rcx, [r11 + VIS_BLK_QKV_W]                  ; W
    lea     r8,  [r10 + VIS_BUF2_OFF]                   ; X = X_ln1
    lea     r9,  [r10 + VIS_ST_NP_OFF]                  ; state = ST_NP
    mov     eax, [rsp + 48]
    push    rax
    push    qword 1152
    push    qword 3584
    call    vis_emit_gemm_f16
    add     rsp, 24

    ; --- Q2: k_vit_rope2d_qkv_sm70 (BUF1 -> Q/K/V planes in BUF2) ---
    mov     edi, (VIS_QMD_BASE_IDX + 2)
    lea     rsi, [rel k_vit_rope2d_qkv_sm70]
    mov     edx, [rsp + 48]                             ; grid_x = N_p
    mov     ecx, VIS_NUM_HEADS                          ; grid_y = 16
    mov     r8d, 1
    mov     r9d, 64                                     ; block = 64
    push    qword 1
    push    qword 0
    push    qword 48
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8,  [rsp + 0]
    mov     r9,  [rsp + 32]
    mov     r11, [rsp + 16]                             ; qkv_plane_bytes
    lea     r10, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x160], r10                          ; Q_out
    add     r10, r11
    mov     [rdx + 0x168], r10                          ; K_out
    add     r10, r11
    mov     [rdx + 0x170], r10                          ; V_out
    lea     r10, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x178], r10                          ; qkv_in = BUF1
    lea     r10, [r9 + VIS_BLK_QKV_B]
    mov     [rdx + 0x180], r10                          ; qkv_bias_f32
    lea     r10, [r8 + VIS_COS1D_OFF]
    mov     [rdx + 0x188], r10                          ; cos1d
    lea     r10, [r8 + VIS_SIN1D_OFF]
    mov     [rdx + 0x190], r10                          ; sin1d
    lea     r10, [r8 + VIS_POSHW_OFF]
    mov     [rdx + 0x198], r10                          ; pos_hw
    mov     eax, [rsp + 48]
    mov     [rdx + 0x1a0], eax                          ; N_p
    mov     dword [rdx + 0x1a4], VIS_NUM_HEADS          ; 16
    mov     dword [rdx + 0x1a8], VIS_QKV_PAD            ; 3584
    mov     dword [rdx + 0x1ac], 1                      ; flags = 1 (in_f16)

    ; --- Q3: k_vit_fa2_d72_varlen_sm70 (Q/K/V BUF2 -> O_f16 BUF1) ---
    mov     edi, (VIS_QMD_BASE_IDX + 3)
    lea     rsi, [rel k_vit_fa2_d72_varlen_sm70]
    mov     edx, [rsp + 64]                             ; grid_x = n_q_ctas
    mov     ecx, VIS_NUM_HEADS                          ; grid_y = 16
    mov     r8d, 1
    mov     r9d, 256
    push    qword 1
    push    qword 0x7000                                ; 28 KiB SMEM
    push    qword 96                                    ; MaxR=R93 + Volta HW headroom (still 2 CTAs/SM!)
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8,  [rsp + 0]
    mov     r11, [rsp + 16]
    lea     r10, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x160], r10                          ; O_out = BUF1
    lea     r10, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x168], r10                          ; Q
    add     r10, r11
    mov     [rdx + 0x170], r10                          ; K
    add     r10, r11
    mov     [rdx + 0x178], r10                          ; V
    mov     qword [rdx + 0x180], 0                      ; cu_seqlens = NULL (single img)
    mov     qword [rdx + 0x188], 0                      ; cta_map = NULL
    mov     eax, [rsp + 48]
    mov     [rdx + 0x190], eax                          ; N_p
    mov     dword [rdx + 0x194], VIS_NUM_HEADS          ; 16
    mov     eax, [rsp + 64]
    mov     [rdx + 0x198], eax                          ; total_q_ctas
    mov     dword [rdx + 0x19c], 0                      ; scale=0 -> 1/sqrt(72)

    ; --- Q4: attn.proj GEMM [N_p, 1152] x [1152, 1152]^T -> BUF2 FP16 ---
    mov     r10, [rsp + 0]
    mov     r11, [rsp + 32]
    mov     edi, (VIS_QMD_BASE_IDX + 4)
    mov     esi, 1
    lea     rdx, [r10 + VIS_BUF2_OFF]                   ; Y = Proj_f16
    lea     rcx, [r11 + VIS_BLK_PROJ_W]
    lea     r8,  [r10 + VIS_BUF1_OFF]                   ; X = O_f16
    lea     r9,  [r10 + VIS_ST_NP_OFF]
    mov     eax, [rsp + 48]
    push    rax
    push    qword 1152
    push    qword 1152
    call    vis_emit_gemm_f16
    add     rsp, 24

    ; --- Q5: Fused X_res += FP16(Proj) + proj_bias + norm2 -> BUF1 FP16 ---
    mov     edi, (VIS_QMD_BASE_IDX + 5)
    lea     rsi, [rel k_vit_layernorm_f16_sm70]
    mov     edx, [rsp + 48]
    mov     ecx, 1
    mov     r8d, 1
    mov     r9d, 256
    push    qword 1
    push    qword 64
    push    qword 48
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]
    mov     r9, [rsp + 32]
    lea     r10, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x160], r10                          ; out_f16 = BUF1 (X_ln2)
    lea     r10, [r8 + VIS_XRES_OFF]
    mov     [rdx + 0x168], r10                          ; x = X_RES (FP32)
    lea     r11, [r9 + VIS_BLK_NORM2_W]
    mov     [rdx + 0x170], r11
    lea     r11, [r9 + VIS_BLK_NORM2_B]
    mov     [rdx + 0x178], r11
    lea     r11, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x180], r11                          ; proj = BUF2 (FP16)
    lea     r11, [r9 + VIS_BLK_PROJ_B]
    mov     [rdx + 0x188], r11                          ; proj_bias_f32
    mov     [rdx + 0x190], r10                          ; res_out_f32 = X_RES (in-place!)
    mov     eax, [rsp + 48]
    mov     [rdx + 0x198], eax
    mov     dword [rdx + 0x19c], VIS_D_V
    mov     dword [rdx + 0x1a0], 0
    mov     dword [rdx + 0x1a4], 5                      ; flags = bit0(fused) | bit2(proj_f16)

    ; --- Q6: mlp.fc1 GEMM [N_p, 1152] x [4352, 1152]^T -> BUF2 FP16 ---
    mov     r10, [rsp + 0]
    mov     r11, [rsp + 32]
    mov     edi, (VIS_QMD_BASE_IDX + 6)
    mov     esi, 1
    lea     rdx, [r10 + VIS_BUF2_OFF]                   ; Y = MLP_mid (68 MiB max)
    lea     rcx, [r11 + VIS_BLK_FC1_W]
    lea     r8,  [r10 + VIS_BUF1_OFF]                   ; X = X_ln2
    lea     r9,  [r10 + VIS_ST_NP_OFF]
    mov     eax, [rsp + 48]
    push    rax
    push    qword 1152
    push    qword 4352
    call    vis_emit_gemm_f16
    add     rsp, 24

    ; --- Q7: k_vit_bias_gelu_tanh_sm70 (in-place on BUF2, zeroes cols 4304..4351) ---
    mov     edi, (VIS_QMD_BASE_IDX + 7)
    lea     rsi, [rel k_vit_bias_gelu_tanh_sm70]
    mov     edx, 9                                      ; ceil(4352 / 512) = 9
    mov     ecx, [rsp + 48]                             ; grid_y = N_p
    mov     r8d, 1
    mov     r9d, 256
    push    qword 1
    push    qword 0
    push    qword 32
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]
    mov     r9, [rsp + 32]
    lea     r10, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x160], r10                          ; out_f16 = BUF2
    mov     [rdx + 0x168], r10                          ; in = BUF2 (in-place!)
    lea     r10, [r9 + VIS_BLK_FC1_B]
    mov     [rdx + 0x170], r10                          ; bias_f32
    mov     eax, [rsp + 48]
    mov     [rdx + 0x178], eax                          ; N_p
    mov     dword [rdx + 0x17c], VIS_F_V_REAL           ; 4304
    mov     dword [rdx + 0x180], VIS_F_V_PAD            ; 4352
    mov     dword [rdx + 0x184], 1                      ; flags = 1 (in_f16)

    ; --- Q8: mlp.fc2 GEMM [N_p, 4352] x [1152, 4352]^T -> BUF1 FP16 ---
    mov     r10, [rsp + 0]
    mov     r11, [rsp + 32]
    mov     edi, (VIS_QMD_BASE_IDX + 8)
    mov     esi, 1
    lea     rdx, [r10 + VIS_BUF1_OFF]                   ; Y = FC2_f16
    lea     rcx, [r11 + VIS_BLK_FC2_W]
    lea     r8,  [r10 + VIS_BUF2_OFF]                   ; X = MLP_mid
    lea     r9,  [r10 + VIS_ST_NP_OFF]
    mov     eax, [rsp + 48]
    push    rax
    push    qword 4352
    push    qword 1152
    call    vis_emit_gemm_f16
    add     rsp, 24

    ; --- Q9: k_vit_bias_res_add_sm70 (X_RES += FP16(FC2) + fc2_bias) ---
    mov     edi, (VIS_QMD_BASE_IDX + 9)
    lea     rsi, [rel k_vit_bias_res_add_sm70]
    mov     edx, 3                                      ; ceil(1152 / 512) = 3
    mov     ecx, [rsp + 48]                             ; grid_y = N_p
    mov     r8d, 1
    mov     r9d, 256
    push    qword 1
    push    qword 0
    push    qword 32
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]
    mov     r9, [rsp + 32]
    mov     qword [rdx + 0x160], 0                      ; out_f16 = NULL
    lea     r10, [r8 + VIS_XRES_OFF]
    mov     [rdx + 0x168], r10                          ; out_f32 = X_RES
    mov     [rdx + 0x170], r10                          ; x = X_RES
    lea     r10, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x178], r10                          ; proj = BUF1 (FP16)
    lea     r10, [r9 + VIS_BLK_FC2_B]
    mov     [rdx + 0x180], r10                          ; bias_f32
    mov     eax, [rsp + 48]
    mov     [rdx + 0x188], eax
    mov     dword [rdx + 0x18c], VIS_D_V                ; 1152
    mov     dword [rdx + 0x190], 2                      ; flags = bit1(proj_f16)

    ; Submit & wait 10-QMD block chain (overlaps with Block b+1 COPY4!)
    xor     edi, edi
    mov     esi, (VIS_QMD_BASE_IDX + 0)
    mov     edx, (VIS_QMD_BASE_IDX + 9)
    call    vis_submit_qmd_chain_wait
    test    eax, eax
    js      .vr_fail

    ; Wait async COPY4 for Block b+1 (if prefetched)
    mov     r14, [rsp + 40]
    lea     rcx, [r14 + 1]
    cmp     rcx, VIS_NUM_BLOCKS
    jae     .vr_blk_next
    mov     rdi, [rsp + 24]
    call    vis_copy4_wait
    test    rax, rax
    js      .vr_fail

.vr_blk_next:
    inc     qword [rsp + 40]
    jmp     .vr_blk_lp
.vr_blks_done:

    ; ========================================================================
    ; MERGER STAGE 1 (Desc 28: norm + fc1 = 40.53 MiB -> G_ACT_VA + 0)
    ; ========================================================================
    lea     r15, [rel g_vis_plan + VSP_DESCS_OFF + 28*VCD_SIZE]
    mov     rdi, [r15 + VCD_HOST_SRC]
    mov     rsi, [r15 + VCD_GPU_DST]
    mov     edx, [r15 + VCD_N_BYTES]
    xor     ecx, ecx
    call    vis_copy4_async
    mov     rdi, rax
    call    vis_copy4_wait
    test    rax, rax
    js      .vr_fail

    ; Q0: k_vit_merger_gelu_erf_sm70 mode=0 (LN(1152) + 2x2 merge -> BUF1 [N_m, 4608] FP16)
    mov     edi, (VIS_QMD_BASE_IDX + 0)
    lea     rsi, [rel k_vit_merger_gelu_erf_sm70]
    mov     edx, [rsp + 60]                             ; W_m
    mov     ecx, [rsp + 56]                             ; H_m
    mov     r8d, 4                                      ; grid_z = 4
    mov     r9d, 256
    push    qword 0                                     ; head
    push    qword 64                                    ; smem
    push    qword 48                                    ; regs (MaxR=R41 + Volta HW headroom)
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]
    mov     r9, [rsp + 8]                               ; G_ACT_VA + 0
    lea     r10, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x160], r10                          ; out_f16 = BUF1
    lea     r10, [r8 + VIS_XRES_OFF]
    mov     [rdx + 0x168], r10                          ; in = X_RES (FP32)
    lea     r10, [r9 + VIS_MRG_NORM_W]
    mov     [rdx + 0x170], r10
    lea     r10, [r9 + VIS_MRG_NORM_B]
    mov     [rdx + 0x178], r10
    mov     eax, [rsp + 60]
    mov     [rdx + 0x180], eax                          ; W_m
    mov     eax, [rsp + 56]
    mov     [rdx + 0x184], eax                          ; H_m
    mov     dword [rdx + 0x188], 0                      ; mode = 0
    mov     dword [rdx + 0x18c], VIS_D_V                ; 1152
    mov     dword [rdx + 0x190], 0                      ; eps -> 1e-6
    mov     dword [rdx + 0x194], 0                      ; flags = 0 (FP32 in, merge order)

    ; Q1: merger.fc1 GEMM [N_m, 4608] x [4608, 4608]^T -> BUF2 FP16
    mov     r10, [rsp + 0]
    mov     r11, [rsp + 8]
    mov     edi, (VIS_QMD_BASE_IDX + 1)
    mov     esi, 1
    lea     rdx, [r10 + VIS_BUF2_OFF]                   ; Y = M_mid
    lea     rcx, [r11 + VIS_MRG_FC1_W]
    lea     r8,  [r10 + VIS_BUF1_OFF]                   ; X = M_in
    lea     r9,  [r10 + VIS_ST_NM_OFF]                  ; state = ST_NM
    mov     eax, [rsp + 52]                             ; N_m
    push    rax
    push    qword 4608
    push    qword 4608
    call    vis_emit_gemm_f16
    add     rsp, 24

    ; Q2: k_vit_merger_gelu_erf_sm70 mode=1 (fc1_bias + exact erf GELU: BUF2 -> BUF1 FP16)
    mov     edi, (VIS_QMD_BASE_IDX + 2)
    lea     rsi, [rel k_vit_merger_gelu_erf_sm70]
    mov     edx, 9                                      ; ceil(4608 / 512) = 9
    mov     ecx, [rsp + 52]                             ; N_m
    mov     r8d, 1
    mov     r9d, 256
    push    qword 1
    push    qword 0
    push    qword 48
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]
    mov     r9, [rsp + 8]
    lea     r10, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x160], r10                          ; out_f16 = BUF1
    lea     r10, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x168], r10                          ; in = BUF2
    lea     r10, [r9 + VIS_MRG_FC1_B]
    mov     [rdx + 0x170], r10                          ; bias_f32
    mov     qword [rdx + 0x178], 0
    mov     eax, [rsp + 52]
    mov     [rdx + 0x180], eax                          ; N_m
    mov     dword [rdx + 0x184], VIS_MERGER_IN          ; 4608
    mov     dword [rdx + 0x188], 1                      ; mode = 1
    mov     dword [rdx + 0x194], 1                      ; flags = 1 (in_f16)

    xor     edi, edi
    mov     esi, (VIS_QMD_BASE_IDX + 0)
    mov     edx, (VIS_QMD_BASE_IDX + 2)
    call    vis_submit_qmd_chain_wait
    test    eax, eax
    js      .vr_fail

    ; ========================================================================
    ; MERGER STAGE 2 (Desc 29: fc2_bias + fc2_weight = 45.02 MiB -> G_ACT_VA + 0)
    ;   Inside Stage 2 buffer: fc2_bias at +0, fc2_weight at +(VIS_MRG_FC2_W - VIS_MRG_FC2_B)
    ; ========================================================================
    lea     r15, [rel g_vis_plan + VSP_DESCS_OFF + 29*VCD_SIZE]
    mov     rdi, [r15 + VCD_HOST_SRC]
    mov     rsi, [r15 + VCD_GPU_DST]
    mov     edx, [r15 + VCD_N_BYTES]
    xor     ecx, ecx
    call    vis_copy4_async
    mov     rdi, rax
    call    vis_copy4_wait
    test    rax, rax
    js      .vr_fail

    ; Q0: merger.fc2 GEMM [N_m, 4608] x [5120, 4608]^T -> BUF2 FP16
    mov     r10, [rsp + 0]
    mov     r11, [rsp + 8]
    mov     edi, (VIS_QMD_BASE_IDX + 0)
    xor     esi, esi                                    ; head
    lea     rdx, [r10 + VIS_BUF2_OFF]                   ; Y = M_out_pre
    lea     rcx, [r11 + (VIS_MRG_FC2_W - VIS_MRG_FC2_B)]
    lea     r8,  [r10 + VIS_BUF1_OFF]                   ; X = M_act
    lea     r9,  [r10 + VIS_ST_NM_OFF]
    mov     eax, [rsp + 52]
    push    rax
    push    qword 4608
    push    qword 5120
    call    vis_emit_gemm_f16
    add     rsp, 24

    ; Q1: k_vit_merger_gelu_erf_sm70 mode=2 (fc2_bias: BUF2 -> BUF1 [N_m, 5120] FP16)
    mov     edi, (VIS_QMD_BASE_IDX + 1)
    lea     rsi, [rel k_vit_merger_gelu_erf_sm70]
    mov     edx, 10                                     ; ceil(5120 / 512) = 10
    mov     ecx, [rsp + 52]                             ; N_m
    mov     r8d, 1
    mov     r9d, 256
    push    qword 1
    push    qword 0
    push    qword 48
    call    vis_emit_qmd
    add     rsp, 24
    mov     r8, [rsp + 0]
    mov     r9, [rsp + 8]                               ; fc2_bias at G_ACT_VA + 0
    lea     r10, [r8 + VIS_BUF1_OFF]
    mov     [rdx + 0x160], r10                          ; out_f16 = BUF1 (final VisOut!)
    lea     r10, [r8 + VIS_BUF2_OFF]
    mov     [rdx + 0x168], r10                          ; in = BUF2
    mov     [rdx + 0x170], r9                           ; bias_f32 = G_ACT_VA + 0
    mov     qword [rdx + 0x178], 0
    mov     eax, [rsp + 52]
    mov     [rdx + 0x180], eax                          ; N_m
    mov     dword [rdx + 0x184], VIS_OUT_DIM            ; 5120
    mov     dword [rdx + 0x188], 2                      ; mode = 2
    mov     dword [rdx + 0x194], 1                      ; flags = 1 (in_f16)

    xor     edi, edi
    mov     esi, (VIS_QMD_BASE_IDX + 0)
    mov     edx, (VIS_QMD_BASE_IDX + 1)
    call    vis_submit_qmd_chain_wait
    test    eax, eax
    js      .vr_fail

    xor     eax, eax
    jmp     .vr_ret
.vr_fail:
    mov     rax, -1
.vr_ret:
    add     rsp, 80
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_vision_encode_all() -> rax = 0 OK, <0 fail
;   Checks DDR4 SHA-256 cache per image; runs GPU 0 Pure-SASS ViT on cache miss;
;   caches [N_m, 5120] FP16 in DDR4 ring; dumps embeddings if --dump-vision-emb set.
; ----------------------------------------------------------------------------
q38_vision_encode_all:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                                     ; [rsp+0]=t0, [rsp+8]=out_ptr, [rsp+16]=out_nm, [rsp+24]=out_bytes

    call    sys_clock_ns
    mov     [rsp + 0], rax
    mov     dword [rel g_vis_last_hits], 0
    mov     dword [rel g_vis_last_patches], 0
    mov     dword [rel g_vis_last_merged], 0

    xor     r12d, r12d                                  ; i = 0
    mov     r13d, [rel g_vis_n_images]
.vea_lp:
    cmp     r12d, r13d
    jae     .vea_done

    mov     rax, r12
    shl     rax, 7
    lea     rbx, [rel g_vis_imgs]
    add     rbx, rax

    mov     eax, [rbx + VI_N_P]
    add     [rel g_vis_last_patches], eax
    mov     eax, [rbx + VI_N_M]
    add     [rel g_vis_last_merged], eax

    ; Lookup (sha256, w_out, h_out) in DDR4 SHA-256 ring cache
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + VI_SHA256]
    mov     edx, [rbx + VI_W_OUT]
    mov     ecx, [rbx + VI_H_OUT]
    lea     r8,  [rsp + 8]
    lea     r9,  [rsp + 16]
    lea     rax, [rsp + 24]
    push    rax
    call    vis_cache_get
    add     rsp, 8
    cmp     eax, 1
    jne     .vea_miss

    ; CACHE HIT (< 1 ms)!
    mov     rax, [rsp + 8]
    mov     [rbx + VI_EMB_PTR], rax
    inc     dword [rel g_vis_last_hits]
    jmp     .vea_next

.vea_miss:
    ; Cold encode on GPU 0 via double-buffered COPY4 + 9 SM70 kernels
    mov     edi, r12d
    call    vis_run_single_image_gpu0
    test    rax, rax
    js      .vea_fail

    ; D2H readback [N_m, 5120] FP16 from G_WF16_VA + VIS_BUF1_OFF -> g_vis_readback_buf
    mov     r14d, [rbx + VI_N_M]
    imul    r14, r14, (VIS_OUT_DIM * 2)                 ; N_m * 10240 bytes
    xor     edi, edi
    mov     rsi, [rel g_vis_readback_buf]
    mov     rdx, [rel g_dev + G_WF16_VA]
    add     rdx, VIS_BUF1_OFF
    mov     rcx, r14
    call    vis_gpu_dma_d2h_chunked
    test    rax, rax
    jnz     .vea_fail

    ; Store in DDR4 SHA-256 ring cache (only after verified D2H readback!)
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + VI_SHA256]
    mov     edx, [rbx + VI_W_OUT]
    mov     ecx, [rbx + VI_H_OUT]
    mov     r8d, [rbx + VI_N_M]
    mov     r9,  [rel g_vis_readback_buf]
    push    r14                                         ; embed_bytes
    call    vis_cache_put
    add     rsp, 8
    test    eax, eax
    jnz     .vea_fail

    ; Fetch stable ring pointer
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + VI_SHA256]
    mov     edx, [rbx + VI_W_OUT]
    mov     ecx, [rbx + VI_H_OUT]
    lea     r8,  [rsp + 8]
    xor     r9d, r9d
    push    qword 0
    call    vis_cache_get
    add     rsp, 8
    cmp     eax, 1
    jne     .vea_fail
    mov     rax, [rsp + 8]
    mov     [rbx + VI_EMB_PTR], rax

.vea_next:
    inc     r12d
    jmp     .vea_lp

.vea_done:
    ; Pass 2: verify every image's ring pointer is still live & non-evicted (safe under ring wraparound)
    xor     r12d, r12d
.vea_v2_lp:
    cmp     r12d, r13d
    jae     .vea_v2_done
    mov     rax, r12
    shl     rax, 7
    lea     rbx, [rel g_vis_imgs]
    add     rbx, rax
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + VI_SHA256]
    mov     edx, [rbx + VI_W_OUT]
    mov     ecx, [rbx + VI_H_OUT]
    lea     r8,  [rsp + 8]
    xor     r9d, r9d
    push    qword 0
    call    vis_cache_get
    add     rsp, 8
    cmp     eax, 1
    je      .vea_v2_set
    ; Re-encode if a prior cached entry was evicted during Pass 1 wraparound
    cmp     dword [rel g_vis_last_hits], 0
    je      .vea_v2_reenc
    dec     dword [rel g_vis_last_hits]
.vea_v2_reenc:
    mov     edi, r12d
    call    vis_run_single_image_gpu0
    test    rax, rax
    js      .vea_fail
    mov     r14d, [rbx + VI_N_M]
    imul    r14, r14, (VIS_OUT_DIM * 2)
    xor     edi, edi
    mov     rsi, [rel g_vis_readback_buf]
    mov     rdx, [rel g_dev + G_WF16_VA]
    add     rdx, VIS_BUF1_OFF
    mov     rcx, r14
    call    vis_gpu_dma_d2h_chunked
    test    rax, rax
    jnz     .vea_fail
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + VI_SHA256]
    mov     edx, [rbx + VI_W_OUT]
    mov     ecx, [rbx + VI_H_OUT]
    mov     r8d, [rbx + VI_N_M]
    mov     r9,  [rel g_vis_readback_buf]
    push    r14
    call    vis_cache_put
    add     rsp, 8
    test    eax, eax
    jnz     .vea_fail
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + VI_SHA256]
    mov     edx, [rbx + VI_W_OUT]
    mov     ecx, [rbx + VI_H_OUT]
    lea     r8,  [rsp + 8]
    xor     r9d, r9d
    push    qword 0
    call    vis_cache_get
    add     rsp, 8
    cmp     eax, 1
    jne     .vea_fail
.vea_v2_set:
    mov     rax, [rsp + 8]
    mov     [rbx + VI_EMB_PTR], rax
    inc     r12d
    jmp     .vea_v2_lp
.vea_v2_done:
    call    sys_clock_ns
    sub     rax, [rsp + 0]
    mov     [rel g_vis_last_ns], rax

    ; Optional --dump-vision-emb <path.bin> diagnostic dump (all images concatenated [N_m, 5120] FP16)
    mov     rdi, [rel g_vis_dump_emb_path]
    test    rdi, rdi
    jz      .vea_ok
    call    sys_openat_wr
    test    rax, rax
    js      .vea_dmp_open_err
    mov     r15, rax                                    ; fd
    xor     r12d, r12d
.vea_dmp_lp:
    cmp     r12d, r13d
    jae     .vea_dmp_close
    mov     rax, r12
    shl     rax, 7
    lea     rbx, [rel g_vis_imgs]
    add     rbx, rax
    mov     rdi, r15
    mov     rsi, [rbx + VI_EMB_PTR]
    mov     edx, [rbx + VI_N_M]
    imul    rdx, rdx, (VIS_OUT_DIM * 2)
    call    sys_write_all
    test    rax, rax
    js      .vea_dmp_err
    inc     r12d
    jmp     .vea_dmp_lp
.vea_dmp_err:
    mov     rdi, r15
    call    sys_close
.vea_dmp_open_err:
    ; FIX5 (alesha-pro/llm.asm#151 40eb00d): explicit [ERR] on unwritable --dump-vision-emb
    lea     rdi, [rel msg_vis_dump_fail]
    call    sys_write_str
    jmp     .vea_fail
.vea_dmp_close:
    mov     rdi, r15
    call    sys_close
.vea_ok:
    xor     eax, eax
    jmp     .vea_ret
.vea_fail:
    mov     rax, -1
.vea_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_vision_setup_mrope(rdi = prompt_toks_u32_ptr, esi = n_prompt) -> rax = 0 OK, <0 fail
;   1. Maps each <|image_pad|> prompt position -> exact [5120] FP16 embedding ptr.
;   2. Plans 3D mRoPE [T, H, W] via vis_plan_mrope_3d + sets g_vis_rope_delta.
;   3. Extends THW to post-prompt decode slots [n_prompt..min(g_max_seq,4096)-1]
;      using (p + rope_delta, p + rope_delta, p + rope_delta).
;   4. Runs k_mrope_3d_interleaved_sm70 on BOTH GPU 0 and GPU 1 -> G_ROPE_VA!
; ----------------------------------------------------------------------------
; ----------------------------------------------------------------------------
; Internal helper: vis_set_rope_fp64_enabled(edi = 0 bypass / 1 enable)
;   Cleanly toggles n_heads in all saved k_rope64_mod_fp64_sm70 QMDs (pf/b8/spec)
;   so 1D FP64 RoPE never overwrites 3D mRoPE / rope_delta-shifted G_ROPE_VA!
; ----------------------------------------------------------------------------
vis_set_rope_fp64_enabled:
    cmp     dword [rel g_rope_fp64], 0
    je      .vsrf_ret
    lea     r8, [rel g_rope_fp64_qmds]
    xor     r9d, r9d
    xor     ecx, ecx
.vsrf_lp:
    mov     rax, [r8 + rcx*8]
    test    rax, rax
    jz      .vsrf_nxt
    mov     [rax + QSLOT_CBUF_OFF + 0x198], edi
    mov     r9, rax
.vsrf_nxt:
    inc     ecx
    cmp     ecx, 6
    jl      .vsrf_lp
    test    r9, r9
    jz      .vsrf_ret
    mfence
    mov     eax, [r9 + QSLOT_CBUF_OFF + 0x198]
    lfence
    mov     dword [rel g_dec_inv_all], 1
.vsrf_ret:
    ret

q38_vision_setup_mrope:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                                     ; [rsp+0]=toks, [rsp+8]=n_prompt, [rsp+16]=n_rope_slots, [rsp+24]=need_1d, [rsp+32]=use_fp64

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rel g_vis_prompt_len], esi

    ; 1. Build per-prompt-position embedding pointer table g_vis_pos_emb_ptr[0..n_prompt-1]
    mov     r8,  [rel g_vis_pos_emb_ptr]
    mov     r9,  rdi                                    ; prompt_toks
    mov     r10d, esi                                   ; n_prompt
    xor     r11d, r11d                                  ; pos = 0
    xor     r13d, r13d                                  ; cur_img = 0
    xor     r14d, r14d                                  ; cur_img_tok = 0
    mov     r15d, [rel g_vis_n_images]
.vsm_map_lp:
    cmp     r11d, r10d
    jae     .vsm_map_done
    mov     eax, [r9 + r11*4]
    cmp     eax, VIS_TOK_IMAGE_PAD
    je      .vsm_is_pad
    mov     qword [r8 + r11*8], 0
    inc     r11d
    jmp     .vsm_map_lp
.vsm_is_pad:
    cmp     r13d, r15d
    jae     .vsm_pad_err
    mov     rax, r13
    shl     rax, 7
    lea     rbx, [rel g_vis_imgs]
    add     rbx, rax
    mov     ecx, [rbx + VI_N_M]
    cmp     r14d, ecx
    jae     .vsm_pad_err
    mov     rax, r14
    imul    rax, rax, (VIS_OUT_DIM * 2)
    add     rax, [rbx + VI_EMB_PTR]
    mov     [r8 + r11*8], rax
    inc     r14d
    cmp     r14d, ecx
    jb      .vsm_pad_next
    ; Finished all N_m tokens for cur_img -> advance to next image
    inc     r13d
    xor     r14d, r14d
.vsm_pad_next:
    inc     r11d
    jmp     .vsm_map_lp
.vsm_map_done:

    ; 2. Call vis_plan_mrope_3d(tokens, n_prompt, grids, n_imgs, 0, 0, thw_host, &rope_delta)
    mov     rdi, [rsp + 0]
    mov     esi, [rsp + 8]
    lea     rdx, [rel g_vis_img_grids]
    mov     ecx, [rel g_vis_n_images]
    xor     r8d, r8d
    xor     r9d, r9d
    lea     rax, [rel g_vis_rope_delta]
    push    rax
    push    qword [rel g_vis_thw_host]
    call    vis_plan_mrope_3d
    add     rsp, 16
    test    eax, eax
    jz      .vsm_plan_ok
    mov     esi, eax
    lea     rdi, [rel msg_vis_mrope_fail]
    call    vis_print_err_rc
    jmp     .vsm_fail
.vsm_plan_ok:

    ; 3. Fill decode/multi-turn positions [n_prompt .. n_rope_slots - 1] up to full g_max_seq (<=262144)
    mov     eax, [rel g_max_seq]
    cmp     eax, 262144
    jbe     .vsm_ns_ok
    mov     eax, 262144
.vsm_ns_ok:
    mov     [rsp + 16], rax                             ; n_rope_slots (full g_max_seq up to 262144!)
    mov     r8,  [rel g_vis_thw_host]
    mov     ecx, [rsp + 8]                              ; p = n_prompt
    mov     r9d, [rel g_vis_rope_delta]                 ; signed delta
.vsm_dec_lp:
    cmp     ecx, eax
    jae     .vsm_dec_done
    mov     edx, ecx
    add     edx, r9d
    jns     .vsm_pos_nn
    xor     edx, edx
.vsm_pos_nn:
    mov     r10, rcx
    imul    r10, 12
    mov     [r8 + r10 + 0], edx
    mov     [r8 + r10 + 4], edx
    mov     [r8 + r10 + 8], edx
    inc     ecx
    jmp     .vsm_dec_lp
.vsm_dec_done:

    ; Scan max 1D coordinate needed across all [0 .. n_rope_slots*3 - 1]
    mov     rcx, [rsp + 16]
    imul    rcx, 3
    xor     edx, edx                                    ; max_coord = 0
    xor     eax, eax
.vsm_mc_lp:
    cmp     rax, rcx
    jae     .vsm_mc_done
    mov     r10d, [r8 + rax*4]
    cmp     r10d, edx
    jbe     .vsm_mc_nxt
    mov     edx, r10d
.vsm_mc_nxt:
    inc     rax
    jmp     .vsm_mc_lp
.vsm_mc_done:
    inc     edx                                         ; need_1d = max_coord + 1
    cmp     edx, 262144
    jbe     .vsm_n1d_ok
    mov     edx, 262144
.vsm_n1d_ok:
    mov     [rsp + 24], rdx                             ; need_1d (1..262144)
    ; Choose FP64 GPU base table generation if g_rope_fp64 != 0 OR need_1d > 4096
    xor     eax, eax
    cmp     dword [rel g_rope_fp64], 0
    jne     .vsm_use_fp64
    cmp     edx, MAX_SEQ
    jbe     .vsm_mode_set
.vsm_use_fp64:
    mov     eax, 1
.vsm_mode_set:
    mov     [rsp + 32], rax                             ; use_fp64 (0 or 1)

    ; 4. Materialize 3D mRoPE into G_ROPE_VA on BOTH GPU 0 and GPU 1!
    xor     r13d, r13d                                  ; rank = 0, 1
.vsm_rank_lp:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     r14, [r12 + G_WF16_VA]

    ; Upload pos_thw[0..n_rope_slots-1] -> VIS_THW_OFF (<= 3 MiB)
    mov     edi, r13d
    lea     rsi, [r14 + VIS_THW_OFF]
    mov     rdx, [rel g_vis_thw_host]
    mov     rcx, [rsp + 16]
    imul    rcx, 12
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vsm_fail

    cmp     qword [rsp + 32], 0
    jne     .vsm_fp64_path

    ; Fast <=4K path: upload cached 1D base table (1 MiB) -> VIS_BUF1_OFF
    mov     edi, r13d
    lea     rsi, [r14 + VIS_BUF1_OFF]
    mov     rdx, [rel g_vis_rope1d_host]
    mov     rcx, (1 << 20)
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vsm_fail

    mov     eax, [rsp + 16]
    lea     edx, [rax + 7]
    shr     edx, 3                                      ; grid_x = ceil(n_rope_slots / 8)
    mov     edi, VIS_QMD_BASE_IDX
    lea     rsi, [rel k_mrope_3d_interleaved_sm70]
    mov     ecx, 1
    mov     r8d, 1
    mov     r9d, 256
    push    qword 0                                     ; head
    push    qword 0                                     ; smem
    push    qword 32                                    ; regs (MaxR=R23 + Volta HW headroom)
    call    vis_emit_qmd
    add     rsp, 24

    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x160], r8                           ; dst_cos = G_ROPE_VA + 0
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x168], r8                           ; dst_sin = G_ROPE_VA + g_rope_sin_off
    lea     r8, [r14 + VIS_BUF1_OFF]
    mov     [rdx + 0x170], r8                           ; src_cos1d
    add     r8, 0x80000
    mov     [rdx + 0x178], r8                           ; src_sin1d
    lea     r8, [r14 + VIS_THW_OFF]
    mov     [rdx + 0x180], r8                           ; pos_thw_u32
    mov     dword [rdx + 0x188], 0                      ; start_slot = 0
    mov     eax, [rsp + 16]
    mov     [rdx + 0x18c], eax                          ; n_tokens = n_rope_slots
    mov     dword [rdx + 0x190], MAX_SEQ                ; max_1d_pos = 4096

    mov     edi, r13d
    mov     esi, VIS_QMD_BASE_IDX
    mov     edx, VIS_QMD_BASE_IDX
    call    vis_submit_qmd_chain_wait
    test    eax, eax
    js      .vsm_fail
    jmp     .vsm_rank_next

.vsm_fp64_path:
    ; Exact FP64 modular 1D table generation up to need_1d (<= 262,144) in G_WF16_VA[0..64 MiB]!
    ; cos1d at G_WF16_VA + 0x0000000 (<=32 MiB), sin1d at G_WF16_VA + 0x2000000 (<=32 MiB)
    mov     ebx, VIS_QMD_BASE_IDX                       ; cur_slot
    xor     ebp, ebp                                    ; pos0 = 0
.vsm_r64_lp:
    mov     r15d, [rsp + 24]                            ; need_1d
    sub     r15d, ebp                                   ; rem
    jbe     .vsm_r64_done
    cmp     r15d, 32768
    jbe     .vsm_r64_chk
    mov     r15d, 32768
.vsm_r64_chk:
    xor     eax, eax
    cmp     ebx, VIS_QMD_BASE_IDX
    je      .vsm_r64_hd
    mov     eax, 1                                      ; chain_prev = 1
.vsm_r64_hd:
    mov     edi, ebx                                    ; slot_idx
    lea     rsi, [rel k_rope64_mod_fp64_sm70]
    mov     edx, 1                                      ; grid_x = n_heads = 1
    mov     ecx, r15d                                   ; grid_y = chunk (<= 32768)
    mov     r8d, 1                                      ; grid_z = 1
    mov     r9d, 32                                     ; block_x = 32
    push    rax                                         ; chain_prev
    push    qword 0                                     ; smem
    push    qword 32                                    ; regs
    call    vis_emit_qmd
    add     rsp, 24
    mov     qword [rdx + 0x160], 0                      ; qk_out_va = 0
    mov     qword [rdx + 0x168], 0                      ; qk_in_va = 0
    mov     r8, [r12 + G_ROPE_VA]
    add     r8, [rel g_rope_invf_off]
    mov     [rdx + 0x170], r8                           ; inv_freq_f64_va
    mov     [rdx + 0x178], r14                          ; cos_out_va = G_WF16_VA + 0
    lea     r8, [r14 + 0x2000000]
    mov     [rdx + 0x180], r8                           ; sin_out_va = G_WF16_VA + 32 MiB
    mov     qword [rdx + 0x188], 0                      ; state_va = 0 (use imm!)
    mov     [rdx + 0x190], ebp                          ; start_pos_imm = pos0
    mov     [rdx + 0x194], r15d                         ; B_imm = chunk
    mov     dword [rdx + 0x198], 1                      ; n_heads = 1
    mov     dword [rdx + 0x19c], 256                    ; head_dim
    mov     dword [rdx + 0x1a0], 0                      ; row_stride
    mov     dword [rdx + 0x1a4], 1                      ; flags = 1 (abs pos*32+j!)
    add     ebp, r15d
    inc     ebx
    jmp     .vsm_r64_lp
.vsm_r64_done:
    ; Chain k_mrope_3d_interleaved_sm70 directly onto end of FP64 1D generator chain!
    mov     eax, [rsp + 16]
    lea     edx, [rax + 7]
    shr     edx, 3                                      ; grid_x = ceil(n_rope_slots / 8)
    mov     edi, ebx                                    ; slot_idx
    lea     rsi, [rel k_mrope_3d_interleaved_sm70]
    mov     ecx, 1
    mov     r8d, 1
    mov     r9d, 256
    push    qword 1                                     ; chain_prev = 1
    push    qword 0                                     ; smem
    push    qword 32                                    ; regs
    call    vis_emit_qmd
    add     rsp, 24

    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x160], r8                           ; dst_cos = G_ROPE_VA + 0
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x168], r8                           ; dst_sin = G_ROPE_VA + g_rope_sin_off
    mov     [rdx + 0x170], r14                          ; src_cos1d = G_WF16_VA + 0
    lea     r8, [r14 + 0x2000000]
    mov     [rdx + 0x178], r8                           ; src_sin1d = G_WF16_VA + 32 MiB
    lea     r8, [r14 + VIS_THW_OFF]
    mov     [rdx + 0x180], r8                           ; pos_thw_u32
    mov     dword [rdx + 0x188], 0                      ; start_slot = 0
    mov     eax, [rsp + 16]
    mov     [rdx + 0x18c], eax                          ; n_tokens = n_rope_slots
    mov     eax, [rsp + 24]
    mov     [rdx + 0x190], eax                          ; max_1d_pos = need_1d

    mov     edi, r13d
    mov     esi, VIS_QMD_BASE_IDX
    mov     edx, ebx                                    ; tail = k_mrope_3d slot
    call    vis_submit_qmd_chain_wait
    test    eax, eax
    js      .vsm_fail

.vsm_rank_next:
    inc     r13d
    cmp     r13d, 2
    jl      .vsm_rank_lp

    ; Bypass 1D k_rope64_mod_fp64_sm70 across pf/b8/spec so decode & Turn 2 preserve rope_delta!
    xor     edi, edi
    call    vis_set_rope_fp64_enabled

    mov     dword [rel g_vis_active], 1
    mov     dword [rel g_vis_rope_dirty], 1
    xor     eax, eax
    jmp     .vsm_ret
.vsm_pad_err:
    mov     esi, VIS_ERR_MISMATCH
    lea     rdi, [rel msg_vis_mrope_fail]
    call    vis_print_err_rc
.vsm_fail:
    mov     rax, -1
.vsm_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_vision_restore_rope1d()
;   Called from q38_engine_reset. Restores clean 1D RoPE tables when dirty (0 ns when clean).
; ----------------------------------------------------------------------------
q38_vision_restore_rope1d:
    cmp     dword [rel g_vis_rope_dirty], 0
    jne     .vrr_do
    ret
.vrr_do:
    push    rbx
    push    r12
    push    r13
    mov     rbx, [rel g_rope_sin_off]
    cmp     rbx, 0x80000
    jbe     .vrr_sz
    mov     rbx, 0x80000
.vrr_sz:
    xor     r13d, r13d
.vrr_lp:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     edi, r13d
    mov     rsi, [r12 + G_ROPE_VA]
    mov     rdx, [rel g_vis_rope1d_host]
    mov     rcx, rbx
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vrr_fail
    mov     edi, r13d
    mov     rsi, [r12 + G_ROPE_VA]
    add     rsi, [rel g_rope_sin_off]
    mov     rdx, [rel g_vis_rope1d_host]
    add     rdx, 0x80000
    mov     rcx, rbx
    call    vis_gpu_dma_h2d_chunked
    test    rax, rax
    jnz     .vrr_fail
    inc     r13d
    cmp     r13d, 2
    jl      .vrr_lp
    mov     edi, 1
    call    vis_set_rope_fp64_enabled
    mov     dword [rel g_vis_rope_dirty], 0
    mov     dword [rel g_vis_active], 0
    mov     dword [rel g_vis_rope_delta], 0
    xor     eax, eax
    jmp     .vrr_ret
.vrr_fail:
    mov     rax, -1
.vrr_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_chunk_has_imgs(edi = start_pos, esi = B) -> eax = 1 if any visual tok else 0
; ----------------------------------------------------------------------------
vis_chunk_has_imgs:
    cmp     dword [rel g_vis_active], 0
    je      .vci_no
    mov     edx, [rel g_vis_prompt_len]
    cmp     edi, edx
    jae     .vci_no
    mov     r8, [rel g_vis_pos_emb_ptr]
    xor     ecx, ecx
.vci_lp:
    cmp     ecx, esi
    jae     .vci_no
    lea     eax, [edi + ecx]
    cmp     eax, edx
    jae     .vci_no
    cmp     qword [r8 + rax*8], 0
    jne     .vci_yes
    inc     ecx
    jmp     .vci_lp
.vci_yes:
    mov     eax, 1
    ret
.vci_no:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_splice_chunk_both(
;     edi = B, esi = start_pos, edx = call_seq, ecx = conv_parity, r8d = ce_call_seq,
;     r9 = tok_ids_u32_ptr
; ) -> eax = 0 OK, -1 fail
;   1. Copies tok_ids -> CTRL_TOKS_OFF and runs standalone k_embed QMD on GPU 0 and GPU 1.
;   2. Converts every <|image_pad|> row [5120] FP16 -> FP32 in g_vis_xfer_va (batched
;      contiguous spans up to 128 rows = 2.56 MiB <= 4 MiB) and DMAs into
;      G_ACT_VA + ACT_X_OFF + row*20480 on BOTH GPU 0 and GPU 1!
;   Caller then launches CTRL_PB_VIS_PF_OFF / CTRL_PB_VIS_B8_OFF (starts at L0 norm!).
; ----------------------------------------------------------------------------
vis_splice_chunk_both:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack locals: [rsp+0]=B, [rsp+4]=start_pos, [rsp+8]=call_seq, [rsp+12]=conv_parity, [rsp+16]=ce_call_seq, [rsp+24]=tok_ids_ptr
    sub     rsp, 40
    mov     [rsp + 0],  edi
    mov     [rsp + 4],  esi
    mov     [rsp + 8],  edx
    mov     [rsp + 12], ecx
    mov     [rsp + 16], r8d
    mov     [rsp + 24], r9

    ; 1. Copy tok_ids and run standalone k_embed QMD on rank 0 and rank 1
    xor     r13d, r13d
.vsb_emb_lp:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    ; Copy B token IDs into [r12 + G_CTRL_VA] + CTRL_TOKS_OFF
    cld
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, [rsp + 24]
    mov     ecx, [rsp + 0]
    rep     movsd
    sfence

    ; Select exact k_embed kernel matching q38_gpu_embd.qtype
    mov     eax, [rel q38_gpu_embd + GSLOT_QTYPE]
    cmp     eax, QT_I8G64_RD32
    je      .vsb_ek_i8
    cmp     eax, QT_I4G64_RD32
    je      .vsb_ek_i4
    cmp     eax, QT_F16
    je      .vsb_ek_f16
    lea     rsi, [rel k_embed_q4_k_batch_q38]
    jmp     .vsb_ek_go
.vsb_ek_i8:
    lea     rsi, [rel k_embed_i8g64_batch_q38]
    jmp     .vsb_ek_go
.vsb_ek_i4:
    lea     rsi, [rel k_embed_i4g64_batch_q38]
    jmp     .vsb_ek_go
.vsb_ek_f16:
    lea     rsi, [rel k_embed_f16_batch_q38]
.vsb_ek_go:
    mov     edi, VIS_QMD_BASE_IDX
    mov     edx, 5                                      ; grid_x = 5
    mov     ecx, [rsp + 0]                              ; grid_y = B
    mov     r8d, 1
    mov     r9d, 128                                    ; block_x = 128
    push    qword 0                                     ; head + SYSMEMBAR
    push    qword 0x400                                 ; smem
    push    qword 48                                    ; regs
    call    vis_emit_qmd
    add     rsp, 24

    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx                          ; out_f32_va = ACT_X_OFF (0)
    mov     r8, r13
    shl     r8, 4
    lea     r9, [rel q38_gpu_embd]
    mov     r8, [r9 + r8 + GSLOT_VA]
    mov     [rdx + 0x168], r8                           ; embd_va
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_TOKS_OFF
    mov     [rdx + 0x170], r8                           ; tok_ids_va
    add     rcx, ACT_STATE_OFF
    mov     [rdx + 0x178], rcx                          ; state_va
    mov     eax, [rsp + 0]
    mov     [rdx + 0x180], eax                          ; B
    mov     eax, [rsp + 4]
    mov     [rdx + 0x184], eax                          ; start_pos
    mov     eax, [rsp + 8]
    mov     [rdx + 0x188], eax                          ; call_seq
    mov     eax, [rsp + 12]
    mov     [rdx + 0x18c], eax                          ; conv_parity
    mov     eax, [rsp + 16]
    mov     [rdx + 0x190], eax                          ; ce_call_seq

    mov     edi, r13d
    mov     esi, VIS_QMD_BASE_IDX
    mov     edx, VIS_QMD_BASE_IDX
    call    vis_submit_qmd_chain_wait
    test    eax, eax
    js      .vsb_fail

    inc     r13d
    cmp     r13d, 2
    jl      .vsb_emb_lp

    ; 2. Splice all visual rows in [start_pos .. start_pos + B - 1] (batched contiguous spans <= 128 rows)
    xor     r14d, r14d                                  ; row = 0..B-1
.vsb_row_lp:
    cmp     r14d, [rsp + 0]
    jae     .vsb_ok
    mov     eax, [rsp + 4]
    add     eax, r14d                                   ; global_pos
    cmp     eax, [rel g_vis_prompt_len]
    jae     .vsb_ok
    mov     r8, [rel g_vis_pos_emb_ptr]
    cmp     qword [r8 + rax*8], 0
    jne     .vsb_span_start
    inc     r14d
    jmp     .vsb_row_lp

.vsb_span_start:
    ; Measure contiguous visual span starting at row r14d (capped at 128 rows = 2.56 MiB FP32)
    mov     r15d, r14d                                  ; span_start = r14d
    xor     ebp, ebp                                    ; span_rows = 0
.vsb_span_cnt:
    cmp     ebp, 128
    jae     .vsb_span_conv
    lea     eax, [r15d + ebp]
    cmp     eax, [rsp + 0]
    jae     .vsb_span_conv
    add     eax, [rsp + 4]
    cmp     eax, [rel g_vis_prompt_len]
    jae     .vsb_span_conv
    mov     r8, [rel g_vis_pos_emb_ptr]
    cmp     qword [r8 + rax*8], 0
    je      .vsb_span_conv
    inc     ebp
    jmp     .vsb_span_cnt

.vsb_span_conv:
    ; Convert ebp visual rows (each 5120 FP16 -> 5120 FP32) into g_vis_xfer_va
    mov     r12, [rel g_vis_xfer_va]                    ; dst f32 cursor
    xor     ebx, ebx                                    ; k = 0..span_rows-1
.vsb_conv_row:
    cmp     ebx, ebp
    jae     .vsb_conv_done
    lea     eax, [r15d + ebx]
    add     eax, [rsp + 4]
    mov     r8, [rel g_vis_pos_emb_ptr]
    mov     r13, [r8 + rax*8]                           ; src [5120] u16 FP16
    xor     r14d, r14d                                  ; d = 0..5119
.vsb_conv_dim:
    movzx   edi, word [r13 + r14*2]
    call    _vis_f16_to_f32bits                         ; clobbers eax, ecx, edx only!
    mov     [r12 + r14*4], eax
    inc     r14d
    cmp     r14d, VIS_OUT_DIM
    jb      .vsb_conv_dim
    add     r12, (VIS_OUT_DIM * 4)                      ; +20480 B
    inc     ebx
    jmp     .vsb_conv_row
.vsb_conv_done:
    sfence

    ; DMA converted FP32 span (ebp * 20480 B) into ACT_X_OFF + span_start*20480 on GPU 0 AND GPU 1!
    mov     r12, r15
    imul    r12, r12, (VIS_OUT_DIM * 4)                 ; dst byte offset
    mov     r13, rbp
    imul    r13, r13, (VIS_OUT_DIM * 4)                 ; span byte length

    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_ACT_VA]
    add     rdi, r12
    mov     rsi, [rel g_vis_xfer_va]
    mov     rdx, r13
    call    gpu_dma_copy
    test    rax, rax
    jnz     .vsb_fail

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_ACT_VA]
    add     rdi, r12
    mov     rsi, [rel g_vis_xfer_va]
    mov     rdx, r13
    call    gpu_dma_copy
    test    rax, rax
    jnz     .vsb_fail

    lea     r14d, [r15d + ebp]                          ; advance row past span
    jmp     .vsb_row_lp

.vsb_ok:
    xor     eax, eax
    jmp     .vsb_ret
.vsb_fail:
    mov     eax, -1
.vsb_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; VISION_ENGINE_INC
