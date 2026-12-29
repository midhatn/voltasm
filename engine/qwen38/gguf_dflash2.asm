; ============================================================================
; gguf_dflash2.asm - Pure x86-64 NASM GGUF v3 Parser + TP=2 Planar Q8_0
;                    Uploader for Qwen3.8-27B-DFlash2 (5L, 81 tensors)
;
; Zero libc. Zero libcuda.so. Reuses G_ACT_VA (77 MiB) as raw staging and
; repacks every Q8_0 shard on-GPU via k_repack_q8_0_planar_sm70 (0 B extra VRAM).
; Allocates selector_successor.weight on GPU 1 with GPU_ALLOC_PEER for NVLink UVA.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_close, sys_fadvise64_dontneed
extern sys_write_str, sys_print_u64
extern gpu_set_active, gpu_alloc, gpu_dma_copy
extern q38_get_act_va, q38_get_stage_va, q38_repack_q8_0_planar

global df2_enabled, df2_mask_tok, df2_mode, df2_fp8_scale_is_f16
global df2_gguf_load, df2_upload_weights, df2_upload_weights_tp1
global df2_gpu_enc_norm, df2_gpu_out_norm, df2_gpu_fc, df2_gpu_5l_kv, df2_gpu_knorm_5l
global df2_gpu_sel_hid, df2_gpu_sel_pred, df2_gpu_sel_succ
global df2_gpu_layers
global df2_gpu_fc_sc, df2_gpu_5l_kv_sc, df2_gpu_sel_hid_sc, df2_gpu_layers_sc

%define DF2_MODE_Q8_0   0
%define DF2_MODE_VFP6   1
%define DF2_MODE_FP8    2
%define DF2_SYS_MUNMAP  11

%define QT_F32          0
%define QT_Q8_0         8

%define GPU_ALLOC_PEER  64
%define STAGE_BYTES     (16 << 20)

; Slab sizes (2 MiB aligned, exact fit with ~1.5 MiB margin)
%define DF2_SLAB0_BYTES 0x40E00000      ; 1,038 MiB (GPU 0: all weights + sel_hid + sel_pred)
%define DF2_SLAB1_BYTES 0x3CC00000      ;   972 MiB (GPU 1: all weights except sel_succ)
%define DF2_PEER_BYTES  0x04200000      ;    66 MiB (GPU 1 PEER: selector_successor.weight)

; Sharding modes
%define DF2_SH_FULL     0
%define DF2_SH_ROW_HALF 1
%define DF2_SH_COL_HALF 2

; Host descriptor (32 bytes)
%define DH_DATA         0
%define DH_QTYPE        8
%define DH_ROWB         12
%define DH_NROWS        16
%define DH_NE0          20
%define DH_SIZE         32

; Host per-layer slots (0..14)
%define DH_SL_ATTN_NORM 0
%define DH_SL_FFN_NORM  1
%define DH_SL_QNORM     2
%define DH_SL_KNORM     3
%define DH_SL_ATTN_CB   4
%define DH_SL_FFN_CB    5
%define DH_SL_ATTN_CP   6
%define DH_SL_FFN_CP    7
%define DH_SL_Q         8
%define DH_SL_K         9
%define DH_SL_V         10
%define DH_SL_O         11
%define DH_SL_GATE      12
%define DH_SL_UP        13
%define DH_SL_DOWN      14
%define DH_LAYER_SLOTS  16

; GPU per-layer VA slots (0..15, each 8 bytes)
%define DF2_G_ATTN_NORM  0
%define DF2_G_FFN_NORM   1
%define DF2_G_QNORM      2
%define DF2_G_KNORM      3
%define DF2_G_ATTN_CBASE 4
%define DF2_G_FFN_CBASE  5
%define DF2_G_ATTN_CPROJ 6
%define DF2_G_FFN_CPROJ  7
%define DF2_G_QKV        8
%define DF2_G_O          9
%define DF2_G_GATE       10
%define DF2_G_UP         11
%define DF2_G_DOWN       12

section .rodata
df2_k_align:     db "general.alignment", 0
df2_k_mask:      db "tokenizer.ggml.mask_token_id", 0

df2_s_enc_norm:  db "enc.output_norm.weight", 0
df2_s_out_norm:  db "output_norm.weight", 0
df2_s_fc:        db "fc.weight", 0
df2_s_sel_hid:   db "selector_hidden.weight", 0
df2_s_sel_pred:  db "selector_predecessor.weight", 0
df2_s_sel_succ:  db "selector_successor.weight", 0

df2_s_anorm:     db "attn_norm.weight", 0
df2_s_fnorm:     db "ffn_norm.weight", 0
df2_s_qnorm:     db "attn_q_norm.weight", 0
df2_s_knorm:     db "attn_k_norm.weight", 0
df2_s_acb:       db "attn_conv_base", 0
df2_s_fcb:       db "ffn_conv_base", 0
df2_s_acp:       db "attn_conv_proj.weight", 0
df2_s_fcp:       db "ffn_conv_proj.weight", 0
df2_s_q:         db "attn_q.weight", 0
df2_s_k:         db "attn_k.weight", 0
df2_s_v:         db "attn_v.weight", 0
df2_s_o:         db "attn_output.weight", 0
df2_s_gate:      db "ffn_gate.weight", 0
df2_s_up:        db "ffn_up.weight", 0
df2_s_down:      db "ffn_down.weight", 0

df2_msg_ok:      db "[OK] DFlash2 GGUF parsed (5L, 81 tensors, mask_id=", 0
df2_msg_end:     db ")", 10, 0
df2_msg_err:     db "[ERR] DFlash2 GGUF load/parse failed!", 10, 0
df2_msg_up_ok:   db "[OK] DFlash2 TP=2 planar Q8_0 weights uploaded (GPU0 MB=", 0
df2_msg_up_g1:   db ", GPU1 MB=", 0
df2_msg_up_err:  db "[ERR] DFlash2 weight upload/repack failed!", 10, 0

section .bss
alignb 32
df2_enabled:      resd 1
df2_mask_tok:     resd 1
df2_mmap_base:    resq 1
df2_mmap_size:    resq 1
df2_data_base:    resq 1
df2_alignment:    resq 1
df2_mmap_fd_p1:   resd 1                        ; fd + 1 (0 = closed)
df2_stat_buf:     resb 160
df2_found_cnt:    resd 1

alignb 32
dh_enc_norm:      resb DH_SIZE
dh_out_norm:      resb DH_SIZE
dh_fc:            resb DH_SIZE
dh_sel_hid:       resb DH_SIZE
dh_sel_pred:      resb DH_SIZE
dh_sel_succ:      resb DH_SIZE
dh_layers:        resb (5 * DH_LAYER_SLOTS * DH_SIZE)

alignb 32
df2_gpu_enc_norm: resq 2
df2_gpu_out_norm: resq 2
df2_gpu_fc:       resq 2
df2_gpu_5l_kv:    resq 2
df2_gpu_knorm_5l: resq 2
df2_gpu_sel_hid:  resq 1
df2_gpu_sel_pred: resq 1
df2_gpu_sel_succ: resq 1
df2_gpu_layers:   resq (2 * 5 * 16)

df2_slab_va:      resq 2
df2_slab_off:     resq 2
df2_slab_lim:     resq 2
df2_stage_va:     resq 1
df2_tp1_upload:   resd 1

section .text

df2_match_cstr:
    push    rsi
    push    rdi
    push    rcx
    push    rdx
    xor     eax, eax
.ml:
    test    rcx, rcx
    jz      .chk
    mov     dl, [rdi]
    test    dl, dl
    jz      .r0
    cmp     dl, [rsi]
    jne     .r0
    inc     rsi
    inc     rdi
    dec     rcx
    jmp     .ml
.chk:
    cmp     byte [rdi], 0
    jne     .r0
    mov     eax, 1
.r0:
    pop     rdx
    pop     rcx
    pop     rdi
    pop     rsi
    ret

df2_skip_val:
    cmp     eax, 0
    je      .s1
    cmp     eax, 1
    je      .s1
    cmp     eax, 7
    je      .s1
    cmp     eax, 2
    je      .s2
    cmp     eax, 3
    je      .s2
    cmp     eax, 4
    je      .s4
    cmp     eax, 5
    je      .s4
    cmp     eax, 6
    je      .s4
    cmp     eax, 10
    je      .s8
    cmp     eax, 11
    je      .s8
    cmp     eax, 12
    je      .s8
    cmp     eax, 8
    je      .sstr
    cmp     eax, 9
    je      .sarr
    ret
.s1: add rbx, 1
    ret
.s2: add rbx, 2
    ret
.s4: add rbx, 4
    ret
.s8: add rbx, 8
    ret
.sstr:
    mov     rcx, [rbx]
    lea     rbx, [rbx + rcx + 8]
    ret
.sarr:
    push    r12
    push    r13
    mov     r12d, [rbx]
    mov     r13, [rbx + 4]
    add     rbx, 12
    cmp     r12d, 0
    je      .a1
    cmp     r12d, 1
    je      .a1
    cmp     r12d, 7
    je      .a1
    cmp     r12d, 2
    je      .a2
    cmp     r12d, 3
    je      .a2
    cmp     r12d, 4
    je      .a4
    cmp     r12d, 5
    je      .a4
    cmp     r12d, 6
    je      .a4
    cmp     r12d, 10
    je      .a8
    cmp     r12d, 11
    je      .a8
    cmp     r12d, 12
    je      .a8
.alp:
    test    r13, r13
    jz      .ad
    mov     eax, r12d
    call    df2_skip_val
    dec     r13
    jmp     .alp
.a1: add rbx, r13
    jmp .ad
.a2: lea rbx, [rbx + r13*2]
    jmp .ad
.a4: lea rbx, [rbx + r13*4]
    jmp .ad
.a8: lea rbx, [rbx + r13*8]
.ad:
    pop     r13
    pop     r12
    ret

; ============================================================================
; df2_gguf_load(rdi = path_cstr) -> rax = 0 ok, -1 err
; ============================================================================
df2_gguf_load:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r14, rdi                            ; save original path_cstr
    call    _df2_release_mmap
    mov     rdi, r14
    mov     qword [rel df2_alignment], 32
    mov     dword [rel df2_mask_tok], 248070
    mov     dword [rel df2_found_cnt], 0
    mov     dword [rel df2_mode], DF2_MODE_Q8_0
    mov     dword [rel df2_fp8_scale_is_f16], 0
    mov     dword [rel df2_enabled], 0

    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [rel df2_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .err_close
    ; Auto-detect HF safetensors directory (S_IFDIR == 0x4000)
    mov     eax, [rel df2_stat_buf + 24]
    and     eax, 0xf000
    cmp     eax, 0x4000
    jne     .not_dir
    mov     rdi, r12
    call    sys_close
    mov     rdi, r14
    call    df2_st_load_dir
    jmp     .ret
.not_dir:
    mov     r13, [rel df2_stat_buf + 48]
    cmp     r13, 16
    jb      .err_close
    mov     [rel df2_mmap_size], r13
    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    cmp     rax, -4096
    ja      .err_close
    mov     [rel df2_mmap_base], rax
    mov     rbx, rax
    lea     eax, [r12 + 1]
    mov     [rel df2_mmap_fd_p1], eax

    cmp     dword [rbx], 0x46554747
    je      .is_gguf
    ; Non-GGUF file -> auto-detect single .safetensors drafter (including sibling config.json)!
    mov     rdi, r14
    call    df2_st_try_config_file
    test    rax, rax
    js      .st_cfg_err
    mov     rdi, rbx
    mov     rsi, r13
    call    df2_st_load_mapped
    test    rax, rax
    jns     .ret
    jmp     .st_unmap_err
.st_cfg_err:
    lea     rdi, [rel df2_st_msg_err]
    call    sys_write_str
.st_unmap_err:
    call    _df2_release_mmap
    mov     rax, -1
    jmp     .ret
.is_gguf:
    cmp     dword [rbx + 4], 3
    jne     .err
    mov     r14, [rbx + 8]
    mov     r15, [rbx + 16]
    add     rbx, 24

.kv_lp:
    test    r15, r15
    jz      .kv_done
    mov     rcx, [rbx]
    lea     rsi, [rbx + 8]
    lea     rbx, [rsi + rcx]
    mov     eax, [rbx]
    add     rbx, 4

    lea     rdi, [rel df2_k_align]
    push    rax
    call    df2_match_cstr
    test    rax, rax
    pop     rax
    jz      .chk_mask
    mov     edx, [rbx]
    mov     [rel df2_alignment], rdx
    jmp     .kv_skip
.chk_mask:
    lea     rdi, [rel df2_k_mask]
    push    rax
    call    df2_match_cstr
    test    rax, rax
    pop     rax
    jz      .kv_skip
    mov     edx, [rbx]
    mov     [rel df2_mask_tok], edx
.kv_skip:
    call    df2_skip_val
    dec     r15
    jmp     .kv_lp
.kv_done:

    mov     rbp, rbx
    mov     r15, r14
.t_skip:
    test    r15, r15
    jz      .t_skip_done
    mov     rcx, [rbx]
    lea     rbx, [rbx + rcx + 8]
    mov     eax, [rbx]
    add     rbx, 4
    shl     rax, 3
    add     rbx, rax
    add     rbx, 12
    dec     r15
    jmp     .t_skip
.t_skip_done:
    mov     rax, rbx
    sub     rax, [rel df2_mmap_base]
    mov     rcx, [rel df2_alignment]
    dec     rcx
    add     rax, rcx
    not     rcx
    and     rax, rcx
    add     rax, [rel df2_mmap_base]
    mov     [rel df2_data_base], rax

    mov     rbx, rbp
    mov     r15, r14
.t_parse:
    test    r15, r15
    jz      .t_done
    mov     rcx, [rbx]
    lea     rsi, [rbx + 8]
    lea     rbx, [rsi + rcx]
    mov     edx, [rbx]
    add     rbx, 4
    mov     r8, [rbx]                           ; ne0
    mov     r9, 1                               ; n_rows = prod(ne1..ne_{n_dims-1})
    add     rbx, 8
    dec     edx
.dim_mul:
    test    edx, edx
    jz      .dim_ok
    imul    r9, [rbx]
    add     rbx, 8
    dec     edx
    jmp     .dim_mul
.dim_ok:
    mov     r10d, [rbx]                         ; qtype
    mov     r11, [rbx + 4]                      ; data offset
    add     rbx, 12

    xor     rdi, rdi
    push    rax
    push    rdx
    cmp     rcx, 6
    jb      .chk_glob
    cmp     dword [rsi], 0x2e6b6c62             ; "blk."
    jne     .chk_glob
    movzx   eax, byte [rsi + 4]
    sub     eax, '0'
    cmp     eax, 5
    jae     .match_done
    cmp     byte [rsi + 5], '.'
    jne     .match_done
    push    rsi
    push    rcx
    push    rax
    add     rsi, 6
    sub     rcx, 6
    mov     edx, -1

    %macro CHK_LSUF 2
        lea     rdi, [rel %1]
        call    df2_match_cstr
        test    rax, rax
        jz      %%no
        mov     edx, %2
        jmp     .lsuf_got
    %%no:
    %endmacro

    CHK_LSUF df2_s_anorm,  DH_SL_ATTN_NORM
    CHK_LSUF df2_s_fnorm,  DH_SL_FFN_NORM
    CHK_LSUF df2_s_qnorm,  DH_SL_QNORM
    CHK_LSUF df2_s_knorm,  DH_SL_KNORM
    CHK_LSUF df2_s_acb,    DH_SL_ATTN_CB
    CHK_LSUF df2_s_fcb,    DH_SL_FFN_CB
    CHK_LSUF df2_s_acp,    DH_SL_ATTN_CP
    CHK_LSUF df2_s_fcp,    DH_SL_FFN_CP
    CHK_LSUF df2_s_q,      DH_SL_Q
    CHK_LSUF df2_s_k,      DH_SL_K
    CHK_LSUF df2_s_v,      DH_SL_V
    CHK_LSUF df2_s_o,      DH_SL_O
    CHK_LSUF df2_s_gate,   DH_SL_GATE
    CHK_LSUF df2_s_up,     DH_SL_UP
    CHK_LSUF df2_s_down,   DH_SL_DOWN

.lsuf_got:
    pop     rax
    pop     rcx
    pop     rsi
    xor     rdi, rdi
    test    edx, edx
    js      .match_done
    shl     eax, 4
    add     eax, edx
    shl     eax, 5
    lea     rdi, [rel dh_layers]
    add     rdi, rax
    jmp     .match_done

.chk_glob:
    %macro CHK_GLOB 2
        lea     rdi, [rel %1]
        call    df2_match_cstr
        test    rax, rax
        jz      %%no
        lea     rdi, [rel %2]
        jmp     .match_done
    %%no:
    %endmacro

    CHK_GLOB df2_s_enc_norm, dh_enc_norm
    CHK_GLOB df2_s_out_norm, dh_out_norm
    CHK_GLOB df2_s_fc,       dh_fc
    CHK_GLOB df2_s_sel_hid,  dh_sel_hid
    CHK_GLOB df2_s_sel_pred, dh_sel_pred
    CHK_GLOB df2_s_sel_succ, dh_sel_succ
    xor     rdi, rdi

.match_done:
    pop     rdx
    pop     rax
    test    rdi, rdi
    jz      .t_next

    mov     rax, r8
    cmp     r10d, QT_F32
    je      .rb_f32
    cmp     r10d, QT_Q8_0
    jne     .err
    shr     rax, 5
    imul    rax, 34
    jmp     .rb_ok
.rb_f32:
    shl     rax, 2
.rb_ok:
    add     r11, [rel df2_data_base]
    mov     [rdi + DH_DATA], r11
    mov     [rdi + DH_QTYPE], r10d
    mov     [rdi + DH_ROWB], eax
    mov     [rdi + DH_NROWS], r9d
    mov     [rdi + DH_NE0], r8d
    inc     dword [rel df2_found_cnt]

.t_next:
    dec     r15
    jmp     .t_parse

.t_done:
    cmp     dword [rel df2_found_cnt], 81
    jne     .err

    mov     dword [rel df2_enabled], 1
    lea     rdi, [rel df2_msg_ok]
    call    sys_write_str
    mov     edi, [rel df2_mask_tok]
    call    sys_print_u64
    lea     rdi, [rel df2_msg_end]
    call    sys_write_str
    xor     eax, eax
    jmp     .ret

.err_close:
    mov     rdi, r12
    call    sys_close
.err:
    call    _df2_release_mmap
    lea     rdi, [rel df2_msg_err]
    call    sys_write_str
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Slab bump allocator & DMA staging helpers
; ============================================================================
df2_slab_alloc:
    ; edi = rank, rsi = nbytes -> rax = gpu_va (0 on overflow)
    add     rsi, 255
    and     rsi, ~255
    mov     ecx, edi
    lea     rdx, [rel df2_slab_off]
    mov     rax, [rdx + rcx*8]
    lea     r8, [rax + rsi]
    lea     r9, [rel df2_slab_lim]
    cmp     r8, [r9 + rcx*8]
    ja      .ovf
    mov     [rdx + rcx*8], r8
    lea     r9, [rel df2_slab_va]
    add     rax, [r9 + rcx*8]
    ret
.ovf:
    xor     eax, eax
    ret

df2_dma_stream:
    ; rdi = gpu_dst, rsi = host_src, rdx = nbytes (active GPU already set)
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
.lp:
    test    r13, r13
    jz      .dn
    mov     rcx, r13
    cmp     rcx, STAGE_BYTES
    jbe     .ok
    mov     rcx, STAGE_BYTES
.ok:
    push    rcx
    mov     rdi, [rel df2_stage_va]
    mov     rsi, r12
    rep     movsb
    sfence
    pop     rdx
    push    rdx
    mov     rdi, rbx
    mov     rsi, [rel df2_stage_va]
    call    gpu_dma_copy
    pop     rax
    add     rbx, rax
    add     r12, rax
    sub     r13, rax
    jmp     .lp
.dn:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Stage raw Q8_0 shard into gpu_dst (inside G_ACT_VA)
; df2_stage_raw(edi = rank, rsi = hdesc, rdx = gpu_dst, ecx = shard_mode)
;   -> rax = bytes_staged, rdx = n_blocks (Q8_0)
df2_stage_raw:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi                           ; rank
    mov     r13, rsi                            ; hdesc
    mov     r14, rdx                            ; gpu_dst
    mov     r15d, ecx                           ; shard_mode

    mov     eax, [r13 + DH_ROWB]
    mov     ebx, [r13 + DH_NROWS]
    mov     ebp, [r13 + DH_NE0]
    shr     ebp, 5                              ; blocks_per_row

    cmp     r15d, DF2_SH_FULL
    je      .sh_full
    cmp     r15d, DF2_SH_ROW_HALF
    je      .sh_row

    ; DF2_SH_COL_HALF: each row takes half_rowb starting at rank * half_rowb
    shr     eax, 1                              ; half_rowb
    shr     ebp, 1                              ; half blocks_per_row
    mov     r8d, eax                            ; half_rowb
    mov     r9, rbx
    imul    r9, r8                              ; total bytes
    mov     r10, rbx
    imul    r10, rbp                            ; total blocks
    push    r9
    push    r10

    mov     r11, [r13 + DH_DATA]                ; host_row_ptr
    test    r12d, r12d
    jz      .ch_r0
    add     r11, r8
.ch_r0:
    mov     eax, [r13 + DH_ROWB]                ; full row stride
    mov     r10, rax                            ; r10 = full rowb
    xor     ebp, ebp                            ; stage_used = 0
    mov     r9, rbx                             ; rem_rows
.ch_lp:
    test    r9, r9
    jz      .ch_flush_end
    lea     rax, [rbp + r8]
    cmp     rax, STAGE_BYTES
    jbe     .ch_cp
    ; Flush stage -> GPU
    sfence
    push    r8
    push    r9
    push    r10
    push    r11
    mov     rdi, r14
    mov     rsi, [rel df2_stage_va]
    mov     rdx, rbp
    call    gpu_dma_copy
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    add     r14, rbp
    xor     ebp, ebp
.ch_cp:
    mov     rdi, [rel df2_stage_va]
    add     rdi, rbp
    mov     rsi, r11
    mov     rcx, r8
    rep     movsb
    add     rbp, r8
    add     r11, r10
    dec     r9
    jmp     .ch_lp
.ch_flush_end:
    test    rbp, rbp
    jz      .ch_done
    sfence
    mov     rdi, r14
    mov     rsi, [rel df2_stage_va]
    mov     rdx, rbp
    call    gpu_dma_copy
.ch_done:
    pop     rdx                                 ; total_blocks
    pop     rax                                 ; total_bytes
    jmp     .ret

.sh_row:
    shr     ebx, 1                              ; half_rows
    mov     r9, rbx
    imul    r9, rax                             ; total_bytes
    mov     r10, rbx
    imul    r10, rbp                            ; total_blocks
    mov     rsi, [r13 + DH_DATA]
    test    r12d, r12d
    jz      .sh_go
    add     rsi, r9
    jmp     .sh_go

.sh_full:
    mov     r9, rbx
    imul    r9, rax                             ; total_bytes
    mov     r10, rbx
    imul    r10, rbp                            ; total_blocks
    mov     rsi, [r13 + DH_DATA]

.sh_go:
    push    r9
    push    r10
    mov     rdi, r14
    mov     rdx, r9
    call    df2_dma_stream
    pop     rdx
    pop     rax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Upload direct F32 tensor into slab: df2_upload_f32(edi = rank, rsi = hdesc) -> rax = gpu_va
df2_upload_f32:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    mov     r13, rsi
    mov     eax, [r13 + DH_ROWB]
    mov     ecx, [r13 + DH_NROWS]
    imul    rax, rcx                            ; total bytes
    mov     rbx, rax
    mov     edi, r12d
    mov     rsi, rbx
    call    df2_slab_alloc
    test    rax, rax
    jz      .f32_ret
    push    rax
    mov     rdi, rax
    mov     rsi, [r13 + DH_DATA]
    mov     rdx, rbx
    call    df2_dma_stream
    pop     rax
.f32_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Upload + planar-repack Q8_0 tensor:
; df2_upload_q8(edi = rank, rsi = hdesc, edx = shard_mode, rcx = dst_va_or_0) -> rax = dst_va
df2_upload_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13, rsi
    mov     r14d, edx
    mov     rbx, rcx

    mov     edi, r12d
    call    q38_get_act_va
    mov     rbp, rax                            ; act_va staging

    mov     edi, r12d
    mov     rsi, r13
    mov     rdx, rbp
    mov     ecx, r14d
    call    df2_stage_raw                       ; rax = nbytes, rdx = nblk
    push    rdx                                 ; save nblk

    test    rbx, rbx
    jnz     .have_dst
    mov     edi, r12d
    mov     rsi, rax
    call    df2_slab_alloc
    mov     rbx, rax
.have_dst:
    pop     rcx                                 ; nblk
    test    rbx, rbx
    jz      .q8_fail

    mov     edi, r12d
    mov     rsi, rbx                            ; dst_planar_va
    mov     rdx, rbp                            ; src_raw_va
    ; ecx = total_blocks
    call    q38_repack_q8_0_planar
    test    rax, rax
    js      .q8_fail
    mov     rax, rbx
    jmp     .q8_ret
.q8_fail:
    xor     eax, eax
.q8_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; df2_upload_weights_tp1() -> rax = 0 ok, -1 err
;   Single-GPU (TP=1) DFlash2 Safetensors upload on GPU 0 (0 GPU-1 calls,
;   0 GPU_ALLOC_PEER, deduplicates DF2_SH_FULL & F32 norms across halves).
; ============================================================================
df2_upload_weights_tp1:
    cmp     dword [rel df2_mode], DF2_MODE_Q8_0
    je      .tp1_bad_mode
    mov     dword [rel df2_tp1_upload], 1
    call    df2_st_upload_weights
    mov     dword [rel df2_tp1_upload], 0
    ret
.tp1_bad_mode:
    mov     rax, -1
    ret

; ============================================================================
; df2_upload_weights() -> rax = 0 ok, -1 err
; ============================================================================
df2_upload_weights:
    mov     dword [rel df2_tp1_upload], 0
    cmp     dword [rel df2_mode], DF2_MODE_Q8_0
    jne     df2_st_upload_weights
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    call    q38_get_stage_va
    mov     [rel df2_stage_va], rax

    xor     r12d, r12d                          ; rank = 0, 1
.rank_lp:
    mov     edi, r12d
    call    gpu_set_active

    ; Allocate weight slab
    mov     rdi, DF2_SLAB0_BYTES
    test    r12d, r12d
    jz      .r0_sz
    mov     rdi, DF2_SLAB1_BYTES
.r0_sz:
    lea     rcx, [rel df2_slab_lim]
    mov     [rcx + r12*8], rdi
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_slab_va]
    mov     [rcx + r12*8], rax
    lea     rcx, [rel df2_slab_off]
    mov     qword [rcx + r12*8], 0

    ; 1. Global F32 norms
    mov     edi, r12d
    lea     rsi, [rel dh_enc_norm]
    call    df2_upload_f32
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_enc_norm]
    mov     [rcx + r12*8], rax

    mov     edi, r12d
    lea     rsi, [rel dh_out_norm]
    call    df2_upload_f32
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_out_norm]
    mov     [rcx + r12*8], rax

    ; Contiguous [5, 128] f32 k_norm table (2560 B)
    mov     edi, r12d
    mov     rsi, 2560
    call    df2_slab_alloc
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_knorm_5l]
    mov     [rcx + r12*8], rax
    mov     r14, rax
    xor     r13d, r13d
.kn_lp:
    mov     eax, r13d
    shl     eax, 4
    add     eax, DH_SL_KNORM
    shl     eax, 5
    lea     rsi, [rel dh_layers]
    mov     rsi, [rsi + rax + DH_DATA]
    mov     rdi, r14
    mov     rdx, 512
    call    df2_dma_stream
    ; Store in df2_gpu_layers[rank][l][DF2_G_KNORM]
    mov     eax, r12d
    imul    eax, 5
    add     eax, r13d
    shl     eax, 4
    add     eax, DF2_G_KNORM
    lea     rcx, [rel df2_gpu_layers]
    mov     [rcx + rax*8], r14
    add     r14, 512
    inc     r13d
    cmp     r13d, 5
    jl      .kn_lp

    ; 2. fc.weight (SH_COL_HALF, [12800, 5120] planar Q8_0)
    mov     edi, r12d
    lea     rsi, [rel dh_fc]
    mov     edx, DF2_SH_COL_HALF
    xor     ecx, ecx
    call    df2_upload_q8
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_fc]
    mov     [rcx + r12*8], rax

    ; 3. Fused df2_5l_kv_fused ([5120, 5120] = stacked [L0_K,L0_V,...,L4_K,L4_V], SH_ROW_HALF)
    mov     edi, r12d
    call    q38_get_act_va
    mov     r14, rax                            ; cur act_va cursor
    mov     r15, rax                            ; act_va base
    xor     r13d, r13d                          ; layer 0..4
    xor     ebx, ebx                            ; total bytes
    xor     ebp, ebp                            ; total blocks
.kv5_lp:
    mov     eax, r13d
    shl     eax, 4
    add     eax, DH_SL_K
    shl     eax, 5
    lea     rsi, [rel dh_layers]
    add     rsi, rax
    mov     edi, r12d
    mov     rdx, r14
    mov     ecx, DF2_SH_ROW_HALF
    call    df2_stage_raw
    add     r14, rax
    add     rbx, rax
    add     rbp, rdx

    mov     eax, r13d
    shl     eax, 4
    add     eax, DH_SL_V
    shl     eax, 5
    lea     rsi, [rel dh_layers]
    add     rsi, rax
    mov     edi, r12d
    mov     rdx, r14
    mov     ecx, DF2_SH_ROW_HALF
    call    df2_stage_raw
    add     r14, rax
    add     rbx, rax
    add     rbp, rdx

    inc     r13d
    cmp     r13d, 5
    jl      .kv5_lp

    mov     edi, r12d
    mov     rsi, rbx
    call    df2_slab_alloc
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_5l_kv]
    mov     [rcx + r12*8], rax
    mov     edi, r12d
    mov     rsi, rax
    mov     rdx, r15
    mov     ecx, ebp
    call    q38_repack_q8_0_planar
    test    rax, rax
    js      .up_err

    ; 4. Per-layer weights (l = 0..4)
    xor     r13d, r13d
.lay_lp:
    ; r15 = &df2_gpu_layers[(rank*5 + l)*16]
    mov     eax, r12d
    imul    eax, 5
    add     eax, r13d
    shl     eax, 7                              ; * 16 * 8 = 128 B
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax

    ; r14 = &dh_layers[l * 16]
    mov     eax, r13d
    shl     eax, 9                              ; * 16 * 32 = 512 B
    lea     r14, [rel dh_layers]
    add     r14, rax

    %macro UP_L_F32 2
        mov     edi, r12d
        lea     rsi, [r14 + (%1)*DH_SIZE]
        call    df2_upload_f32
        test    rax, rax
        jz      .up_err
        mov     [r15 + (%2)*8], rax
    %endmacro

    %macro UP_L_Q8 3
        mov     edi, r12d
        lea     rsi, [r14 + (%1)*DH_SIZE]
        mov     edx, %3
        xor     ecx, ecx
        call    df2_upload_q8
        test    rax, rax
        jz      .up_err
        mov     [r15 + (%2)*8], rax
    %endmacro

    UP_L_F32 DH_SL_ATTN_NORM, DF2_G_ATTN_NORM
    UP_L_F32 DH_SL_FFN_NORM,  DF2_G_FFN_NORM
    UP_L_F32 DH_SL_QNORM,     DF2_G_QNORM
    UP_L_F32 DH_SL_ATTN_CB,   DF2_G_ATTN_CBASE
    UP_L_F32 DH_SL_FFN_CB,    DF2_G_FFN_CBASE

    UP_L_Q8  DH_SL_ATTN_CP,   DF2_G_ATTN_CPROJ, DF2_SH_FULL
    UP_L_Q8  DH_SL_FFN_CP,    DF2_G_FFN_CPROJ,  DF2_SH_FULL

    ; Fused Q+K+V (SH_ROW_HALF -> [Q:2048, K:512, V:512], M=3072)
    mov     edi, r12d
    call    q38_get_act_va
    push    rax                                 ; act_va base
    mov     rbx, rax                            ; cursor
    xor     ebp, ebp                            ; total bytes
    push    qword 0                             ; total blocks on stack

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_Q*DH_SIZE]
    mov     rdx, rbx
    mov     ecx, DF2_SH_ROW_HALF
    call    df2_stage_raw
    add     rbx, rax
    add     rbp, rax
    add     [rsp], rdx

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_K*DH_SIZE]
    mov     rdx, rbx
    mov     ecx, DF2_SH_ROW_HALF
    call    df2_stage_raw
    add     rbx, rax
    add     rbp, rax
    add     [rsp], rdx

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_V*DH_SIZE]
    mov     rdx, rbx
    mov     ecx, DF2_SH_ROW_HALF
    call    df2_stage_raw
    add     rbx, rax
    add     rbp, rax
    add     [rsp], rdx

    mov     edi, r12d
    mov     rsi, rbp
    call    df2_slab_alloc
    pop     rcx                                 ; total_blocks
    pop     rdx                                 ; act_va base
    test    rax, rax
    jz      .up_err
    mov     [r15 + DF2_G_QKV*8], rax
    mov     edi, r12d
    mov     rsi, rax
    call    q38_repack_q8_0_planar
    test    rax, rax
    js      .up_err

    UP_L_Q8  DH_SL_O,         DF2_G_O,          DF2_SH_COL_HALF
    UP_L_Q8  DH_SL_GATE,      DF2_G_GATE,       DF2_SH_ROW_HALF
    UP_L_Q8  DH_SL_UP,        DF2_G_UP,         DF2_SH_ROW_HALF
    UP_L_Q8  DH_SL_DOWN,      DF2_G_DOWN,       DF2_SH_COL_HALF

    inc     r13d
    cmp     r13d, 5
    jl      .lay_lp

    ; 5. Selector weights (GPU 0: sel_hid + sel_pred; GPU 1 PEER: sel_succ!)
    test    r12d, r12d
    jnz     .sel_g1

    xor     edi, edi
    lea     rsi, [rel dh_sel_hid]
    mov     edx, DF2_SH_FULL
    xor     ecx, ecx
    call    df2_upload_q8
    test    rax, rax
    jz      .up_err
    mov     [rel df2_gpu_sel_hid], rax

    xor     edi, edi
    lea     rsi, [rel dh_sel_pred]
    mov     edx, DF2_SH_FULL
    xor     ecx, ecx
    call    df2_upload_q8
    test    rax, rax
    jz      .up_err
    mov     [rel df2_gpu_sel_pred], rax
    jmp     .rank_next

.sel_g1:
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, DF2_PEER_BYTES
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .up_err
    mov     [rel df2_gpu_sel_succ], rax

    mov     edi, 1
    lea     rsi, [rel dh_sel_succ]
    mov     edx, DF2_SH_FULL
    mov     rcx, rax
    call    df2_upload_q8
    test    rax, rax
    jz      .up_err

.rank_next:
    inc     r12d
    cmp     r12d, 2
    jl      .rank_lp

    lea     rdi, [rel df2_msg_up_ok]
    call    sys_write_str
    mov     rdi, [rel df2_slab_off]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel df2_msg_up_g1]
    call    sys_write_str
    mov     rdi, [rel df2_slab_off + 8]
    add     rdi, 67543040
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel df2_msg_end]
    call    sys_write_str

    xor     eax, eax
    jmp     .up_rel

.up_err:
    lea     rdi, [rel df2_msg_up_err]
    call    sys_write_str
    mov     rax, -1
.up_rel:
    push    rax
    call    _df2_release_mmap
    pop     rax
.up_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Unmap drafter mmap, best-effort evict page cache via fadvise64(DONTNEED), close fd.
_df2_release_mmap:
    push    rbx
    mov     rdi, [rel df2_mmap_base]
    test    rdi, rdi
    jz      .rm_fd
    mov     rsi, [rel df2_mmap_size]
    mov     eax, DF2_SYS_MUNMAP
    syscall
    mov     qword [rel df2_mmap_base], 0
    mov     qword [rel df2_mmap_size], 0
.rm_fd:
    mov     ebx, [rel df2_mmap_fd_p1]
    test    ebx, ebx
    jz      .rm_done
    mov     dword [rel df2_mmap_fd_p1], 0
    dec     ebx
    mov     edi, ebx
    call    sys_fadvise64_dontneed
    mov     edi, ebx
    call    sys_close
.rm_done:
    pop     rbx
    ret

%include "df2_safetensors.inc"
