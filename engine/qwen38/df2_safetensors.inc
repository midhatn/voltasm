; ============================================================================
; df2_safetensors.inc - Native Co-Quantized DFlash2 Safetensors Loader &
;                       Host-Side RD32 Packer (V100-FP6 E2M3 & FP8-E4M3)
;                       Included by gguf_dflash2.asm (0 impact on GGUF path!)
;
; Supports --dflash2 <dir|file.safetensors>:
;   - Auto-detects vfp6_e2m3 (47x VFP6 + 2x INT8_g64 codebooks + 32x F32)
;     vs fp8_e4m3_rowwise (47x FP8-E4M3 + 2x INT8_g64 codebooks + 32x F32)
;   - Packs VFP6 into exact 6,400 B QT_VFP6_RD32 tiles (~780 MiB/GPU, -256 MiB!)
;     and FP8 into exact 8,192 B QT_FP8E4M3_RD32 tiles + contiguous S_eff
;     row scales (~980 MiB/GPU, -56 MiB!)
;   - Uploads candidate_selector predecessor/successor INT8 g=64 codebooks
;     bit-exact into planar Q8_0 (duplicating each g=64 FP16 scale x2) so
;     existing selector kernels run unchanged at 0.0 error!
; ============================================================================

; Exact 2 MiB-aligned VRAM slab sizes for VFP6 and FP8 drafters
%define DF2_VFP6_SLAB0_BYTES    0x31400000      ; 788 MiB (779.4 MiB used)
%define DF2_VFP6_SLAB1_BYTES    0x2D000000      ; 720 MiB (714.0 MiB used + 66 MiB peer)
%define DF2_VFP6_SLAB1_TP1_BYTES 0x29C00000     ; 668 MiB (664.1 MiB sharded-only, -52 MiB shared!)
%define DF2_FP8_SLAB0_BYTES     0x3DC00000      ; 988 MiB (979.9 MiB used)
%define DF2_FP8_SLAB1_BYTES     0x39A00000      ; 922 MiB (914.2 MiB used + 66 MiB peer)
%define DF2_FP8_SLAB1_TP1_BYTES 0x35800000      ; 856 MiB (851.1 MiB sharded-only, -66 MiB shared!)

%define DF2_ST_STAGE_FLUSH      (4 << 20)       ; 4 MiB H2D staging flush watermark

; Safetensors dtype codes
%define DF2_DT_NONE             0
%define DF2_DT_F32              1
%define DF2_DT_F16              2
%define DF2_DT_U8               4
%define DF2_DT_I8               5
%define DF2_DT_U32              7

; Quantized slot kinds
%define DF2_QK_F32              0
%define DF2_QK_VFP6             1
%define DF2_QK_FP8              2
%define DF2_QK_I8G64            3

; Linux munmap + vocab guard
%define DF2_VOCAB_SIZE          248320

; Per-tensor safetensors descriptor (128 bytes, power-of-2 stride)
%define DS_DATA_A               0               ; u64 ptr: lo4 / qweight / F32
%define DS_DATA_B               8               ; u64 ptr: hi2 (VFP6)
%define DS_DATA_S               16              ; u64 ptr: scales
%define DS_BYTES_A              24              ; u64 byte size of A
%define DS_BYTES_B              32              ; u64 byte size of B
%define DS_BYTES_S              40              ; u64 byte size of S
%define DS_M                    48              ; u32 rows (lo4 / qweight)
%define DS_K                    52              ; u32 cols (lo4*8 / qweight)
%define DS_QKIND                56              ; u32 DF2_QK_*
%define DS_MASK                 60              ; u16 bit0=A, bit1=B, bit2=S
%define DS_SC_DT                62              ; u16 scales dtype (1=F32, 2=F16)
%define DS_B_M                  64              ; u32 hi2 dim0
%define DS_B_K                  68              ; u32 hi2 dim1
%define DS_S_ND                 72              ; u32 scales ndims
%define DS_S_D0                 76              ; u32 scales dim0
%define DS_S_D1                 80              ; u32 scales dim1
%define DS_F_ND                 84              ; u32 F32 ndims
%define DS_F_D0                 88              ; u32 F32 dim0
%define DS_F_D1                 92              ; u32 F32 dim1
%define DS_F_D2                 96              ; u32 F32 dim2
%define DS_SIZE                 128
%define DS_SHIFT                7               ; log2(DS_SIZE)
%define DS_LAYER_SHIFT          11              ; log2(16 * DS_SIZE)

; Global slot indices in df2_st_glob[6]
%define DF2_ST_ENC_NORM         0
%define DF2_ST_OUT_NORM         1
%define DF2_ST_FC               2
%define DF2_ST_SEL_HID          3
%define DF2_ST_SEL_PRED         4
%define DF2_ST_SEL_SUCC         5

section .rodata
align 16
df2_wrow_lut:   db 0,1,2,3, 8,9,10,11, 4,5,6,7, 12,13,14,15
                db 16,17,18,19, 24,25,26,27, 20,21,22,23, 28,29,30,31

df2_st_f_sh1:   db "/model-00001-of-00001.safetensors", 0
df2_st_f_sh0:   db "/model.safetensors", 0
df2_st_f_cfg:   db "/config.json", 0
df2_st_dot:     db ".", 0
df2_st_k_meta:  db "__metadata__", 0
df2_st_k_dt:    db "dtype", 0
df2_st_k_sh:    db "shape", 0
df2_st_k_off:   db "data_offsets", 0
df2_st_k_mask:  db "mask_token_id", 0

df2_st_dt_f32:  db "F32", 0
df2_st_dt_f16:  db "F16", 0
df2_st_dt_u8:   db "U8", 0
df2_st_dt_i8:   db "I8", 0
df2_st_dt_u32:  db "U32", 0

df2_st_suf_lo4: db ".lo4", 0
df2_st_suf_hi2: db ".hi2", 0
df2_st_suf_qw:  db ".qweight", 0
df2_st_suf_sc:  db ".scales", 0

; Global safetensors keys
df2_st_g_enc:   db "hidden_norm.weight", 0
df2_st_g_out:   db "norm.weight", 0
df2_st_g_fc:    db "fc", 0
df2_st_g_shid:  db "candidate_selector.hidden_projection", 0
df2_st_g_spred: db "candidate_selector.predecessor_codebook", 0
df2_st_g_ssucc: db "candidate_selector.successor_codebook", 0

; Per-layer safetensors keys (after "layers.<l>.")
df2_st_l_anorm: db "input_layernorm.weight", 0
df2_st_l_fnorm: db "post_attention_layernorm.weight", 0
df2_st_l_qnorm: db "self_attn.q_norm.weight", 0
df2_st_l_knorm: db "self_attn.k_norm.weight", 0
df2_st_l_acb:   db "attention_conv.base_kernel", 0
df2_st_l_fcb:   db "mlp_conv.base_kernel", 0
df2_st_l_acp:   db "attention_conv.kernel_projection", 0
df2_st_l_fcp:   db "mlp_conv.kernel_projection", 0
df2_st_l_q:     db "self_attn.q_proj", 0
df2_st_l_k:     db "self_attn.k_proj", 0
df2_st_l_v:     db "self_attn.v_proj", 0
df2_st_l_o:     db "self_attn.o_proj", 0
df2_st_l_gate:  db "mlp.gate_proj", 0
df2_st_l_up:    db "mlp.up_proj", 0
df2_st_l_down:  db "mlp.down_proj", 0

df2_st_msg_ok1: db "[OK] DFlash2 Safetensors parsed (5L, 81 tensors, mode=", 0
df2_st_m_vfp6:  db "V100-FP6", 0
df2_st_m_fp8:   db "FP8-E4M3", 0
df2_st_msg_ok2: db ", mask_id=", 0
df2_st_msg_err: db "[ERR] DFlash2 Safetensors load/parse failed!", 10, 0
df2_st_up_ok1:  db "[OK] DFlash2 TP=2 ", 0
df2_st_up_tp1:  db "[OK] DFlash2 TP=1 ", 0
df2_st_up_ok2:  db " weights uploaded (GPU0 MB=", 0

section .bss
alignb 32
df2_mode:               resd 1
df2_fp8_scale_is_f16:   resd 1
df2_st_data_lim:        resq 1

alignb 32
df2_gpu_fc_sc:          resq 2
df2_gpu_5l_kv_sc:       resq 2
df2_gpu_sel_hid_sc:     resq 1
df2_gpu_layers_sc:      resq (2 * 5 * 16)

alignb 32
df2_st_glob:            resb (6 * DS_SIZE)
df2_st_layers:          resb (5 * 16 * DS_SIZE)

df2_st_path_buf:        resb 1024
df2_st_dir_buf:         resb 1024
df2_st_key_buf:         resb 256
df2_st_base_buf:        resb 256
df2_st_fld_buf:         resb 64
df2_st_val_buf:         resb 32

section .text

; ----------------------------------------------------------------------------
; String helpers (pure x86-64, zero libc)
; ----------------------------------------------------------------------------
_df2s_streq:
    push    rdi
    push    rsi
.lp:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    jmp     .rt
.ne:
    xor     eax, eax
.rt:
    pop     rsi
    pop     rdi
    ret

_df2s_ends_with:
    ; rdi = str, rsi = suffix -> rax = base_len if ends with suffix, else -1
    push    rbx
    push    rcx
    push    rdx
    mov     rcx, rdi
.l1:
    cmp     byte [rcx], 0
    je      .l1d
    inc     rcx
    jmp     .l1
.l1d:
    sub     rcx, rdi
    mov     rdx, rsi
.l2:
    cmp     byte [rdx], 0
    je      .l2d
    inc     rdx
    jmp     .l2
.l2d:
    sub     rdx, rsi
    cmp     rcx, rdx
    jb      .no
    mov     rbx, rcx
    sub     rbx, rdx
    lea     rax, [rdi + rbx]
    xor     rcx, rcx
.cm:
    cmp     rcx, rdx
    jae     .yes
    mov     r8b, [rax + rcx]
    cmp     r8b, [rsi + rcx]
    jne     .no
    inc     rcx
    jmp     .cm
.yes:
    mov     rax, rbx
    jmp     .rt
.no:
    mov     rax, -1
.rt:
    pop     rdx
    pop     rcx
    pop     rbx
    ret

_df2s_join_path:
    ; rdi = dst[1024], rsi = dir, rdx = suffix ("/...") -> rax = 0 ok, -1 overflow
    push    rbx
    xor     ecx, ecx
.d_lp:
    mov     al, [rsi + rcx]
    test    al, al
    jz      .d_done
    cmp     ecx, 900
    jae     .ovf
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .d_lp
.d_done:
.strip:
    cmp     ecx, 1
    jbe     .s_cp
    cmp     byte [rdi + rcx - 1], '/'
    jne     .s_cp
    dec     ecx
    jmp     .strip
.s_cp:
    xor     ebx, ebx
.s_lp:
    mov     al, [rdx + rbx]
    cmp     ecx, 1023
    jae     .ovf
    mov     [rdi + rcx], al
    test    al, al
    jz      .ok
    inc     ecx
    inc     ebx
    jmp     .s_lp
.ok:
    xor     eax, eax
    pop     rbx
    ret
.ovf:
    mov     rax, -1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Minimal bounds-checked JSON helpers (rsi = cur, r15 = end)
; ----------------------------------------------------------------------------
_df2j_ws:
.lp:
    cmp     rsi, r15
    jae     .dn
    movzx   eax, byte [rsi]
    cmp     al, ' '
    je      .adv
    cmp     al, 9
    je      .adv
    cmp     al, 10
    je      .adv
    cmp     al, 13
    je      .adv
    ret
.adv:
    inc     rsi
    jmp     .lp
.dn:
    ret

_df2j_str:
    ; rdi = out_buf, edx = max_cap -> rax = len (or -1 err); advances rsi past '"'
    push    rbx
    push    rcx
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '"'
    jne     .err
    inc     rsi
    xor     ecx, ecx
    dec     edx
.lp:
    cmp     rsi, r15
    jae     .err
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     al, '"'
    je      .ok
    cmp     al, '\'
    jne     .st
    cmp     rsi, r15
    jae     .err
    movzx   eax, byte [rsi]
    inc     rsi
.st:
    cmp     ecx, edx
    jae     .lp
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .lp
.ok:
    mov     byte [rdi + rcx], 0
    mov     rax, rcx
    pop     rcx
    pop     rbx
    ret
.err:
    mov     rax, -1
    pop     rcx
    pop     rbx
    ret

_df2j_u64:
    ; parses unsigned decimal integer -> rax = val, edx = 1 ok / 0 err (or u64 overflow); advances rsi
    push    r8
    call    _df2j_ws
    xor     eax, eax
    xor     edx, edx
    mov     r8, 1844674407370955161             ; UINT64_MAX / 10
.lp:
    cmp     rsi, r15
    jae     .dn
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .dn
    cmp     rax, r8
    ja      .ovf
    jb      .ok_mul
    cmp     ecx, 5
    ja      .ovf
.ok_mul:
    imul    rax, rax, 10
    add     rax, rcx
    mov     edx, 1
    inc     rsi
    jmp     .lp
.ovf:
    xor     eax, eax
    xor     edx, edx
.dn:
    pop     r8
    ret

_df2j_skip:
    ; ecx = depth -> rax = 0 ok, -1 err; skips any JSON value cleanly
    push    rbx
    cmp     ecx, 32
    jae     .err
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    movzx   eax, byte [rsi]
    cmp     al, '"'
    je      .s_str
    cmp     al, '{'
    je      .s_obj
    cmp     al, '['
    je      .s_arr
.s_prim:
    cmp     rsi, r15
    jae     .ok
    movzx   eax, byte [rsi]
    cmp     al, ','
    je      .ok
    cmp     al, '}'
    je      .ok
    cmp     al, ']'
    je      .ok
    cmp     al, ' '
    je      .ok
    cmp     al, 9
    je      .ok
    cmp     al, 10
    je      .ok
    cmp     al, 13
    je      .ok
    inc     rsi
    jmp     .s_prim
.s_str:
    inc     rsi
.ss_lp:
    cmp     rsi, r15
    jae     .err
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     al, '"'
    je      .ok
    cmp     al, '\'
    jne     .ss_lp
    cmp     rsi, r15
    jae     .err
    inc     rsi
    jmp     .ss_lp
.s_obj:
    inc     rsi
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '}'
    je      .close_ok
.so_lp:
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '"'
    jne     .err
    inc     ecx
    call    _df2j_skip
    dec     ecx
    test    rax, rax
    js      .err
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ':'
    jne     .err
    inc     rsi
    inc     ecx
    call    _df2j_skip
    dec     ecx
    test    rax, rax
    js      .err
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ','
    je      .so_comma
    cmp     byte [rsi], '}'
    je      .close_ok
    jmp     .err
.so_comma:
    inc     rsi
    jmp     .so_lp
.s_arr:
    inc     rsi
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ']'
    je      .close_ok
.sa_lp:
    inc     ecx
    call    _df2j_skip
    dec     ecx
    test    rax, rax
    js      .err
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ','
    je      .sa_comma
    cmp     byte [rsi], ']'
    je      .close_ok
    jmp     .err
.sa_comma:
    inc     rsi
    jmp     .sa_lp
.close_ok:
    inc     rsi
.ok:
    xor     eax, eax
    pop     rbx
    ret
.err:
    mov     rax, -1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Optional mask_token_id reader from <dir>/config.json
;   rdi = dir_cstr -> rax = 0 ok (including absent config.json), -1 if out-of-vocab mask_token_id
; ----------------------------------------------------------------------------
_df2_st_try_config:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    xor     r14d, r14d                          ; ret = 0
    mov     rsi, rdi
    lea     rdi, [rel df2_st_path_buf]
    lea     rdx, [rel df2_st_f_cfg]
    call    _df2s_join_path
    test    rax, rax
    js      .done
    lea     rdi, [rel df2_st_path_buf]
    call    sys_openat_ro
    test    rax, rax
    js      .done
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [rel df2_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .cl
    mov     r13, [rel df2_stat_buf + 48]
    cmp     r13, 16
    jb      .cl
    cmp     r13, (1 << 20)
    ja      .cl
    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    cmp     rax, -4096
    ja      .cl
    mov     rbx, rax
    lea     r15, [rbx + r13]
    mov     rsi, rbx
.sc_lp:
    lea     rax, [rsi + 16]
    cmp     rax, r15
    jae     .unmap
    cmp     byte [rsi], '"'
    jne     .sc_nxt
    lea     rdi, [rel df2_st_k_mask]
    mov     rcx, 13
    push    rsi
    inc     rsi
    call    df2_match_cstr
    pop     rsi
    test    eax, eax
    jz      .sc_nxt
    cmp     byte [rsi + 14], '"'
    jne     .sc_nxt
    push    rsi
    add     rsi, 15
    call    _df2j_ws
    cmp     rsi, r15
    jae     .sc_pop_nxt
    cmp     byte [rsi], ':'
    jne     .sc_pop_nxt
    inc     rsi
    call    _df2j_ws
    cmp     rsi, r15
    jae     .sc_pop_nxt
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .sc_pop_nxt                         ; non-numeric (e.g. null) -> keep scanning!
    call    _df2j_u64
    pop     rcx                                 ; discard saved rsi
    test    edx, edx
    jz      .cfg_oob                            ; u64 numeric overflow -> reject!
    cmp     rax, DF2_VOCAB_SIZE
    jae     .cfg_oob
    mov     [rel df2_mask_tok], eax
    jmp     .unmap
.cfg_oob:
    mov     r14, -1
    jmp     .unmap
.sc_pop_nxt:
    pop     rsi
.sc_nxt:
    inc     rsi
    jmp     .sc_lp
.unmap:
    mov     rdi, rbx
    mov     rsi, r13
    mov     eax, DF2_SYS_MUNMAP
    syscall
.cl:
    mov     rdi, r12
    call    sys_close
.done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Read sibling config.json when --dflash2 is given a bare .safetensors file path
;   rdi = file_path_cstr -> rax = 0 ok, -1 invalid out-of-vocab mask_token_id
df2_st_try_config_file:
    push    rbx
    push    r12
    mov     r12, rdi
    mov     rbx, -1
    xor     ecx, ecx
.sl_lp:
    mov     al, [r12 + rcx]
    test    al, al
    jz      .sl_done
    cmp     al, '/'
    jne     .sl_nxt
    mov     rbx, rcx
.sl_nxt:
    inc     rcx
    jmp     .sl_lp
.sl_done:
    test    rbx, rbx
    js      .use_dot
    jz      .use_root
    cmp     rbx, 900
    jae     .skip
    lea     rdi, [rel df2_st_dir_buf]
    mov     rsi, r12
    mov     rcx, rbx
    cld
    rep     movsb
    mov     byte [rdi], 0
    lea     rdi, [rel df2_st_dir_buf]
    call    _df2_st_try_config
    jmp     .rt
.use_root:
    lea     rdi, [rel df2_st_dir_buf]
    mov     word [rdi], '/'
    call    _df2_st_try_config
    jmp     .rt
.use_dot:
    lea     rdi, [rel df2_st_dot]
    call    _df2_st_try_config
    jmp     .rt
.skip:
    xor     eax, eax
.rt:
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Classify safetensors tensor key df2_st_key_buf -> rax = ds_ptr (or 0), edx = part
;   part: 0=F32, 1=.lo4, 2=.hi2, 3=.qweight, 4=.scales
; ----------------------------------------------------------------------------
_df2_st_classify:
    push    rbx
    push    rcx
    push    rsi
    push    rdi
    push    r8

    lea     rdi, [rel df2_st_key_buf]
    xor     ebx, ebx

    lea     rsi, [rel df2_st_suf_lo4]
    call    _df2s_ends_with
    test    rax, rax
    jns     .got_p1
    lea     rsi, [rel df2_st_suf_hi2]
    call    _df2s_ends_with
    test    rax, rax
    jns     .got_p2
    lea     rsi, [rel df2_st_suf_qw]
    call    _df2s_ends_with
    test    rax, rax
    jns     .got_p3
    lea     rsi, [rel df2_st_suf_sc]
    call    _df2s_ends_with
    test    rax, rax
    jns     .got_p4
    lea     rsi, [rel df2_st_key_buf]
    lea     rdi, [rel df2_st_base_buf]
.cp_full:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .base_ok
    inc     rsi
    inc     rdi
    jmp     .cp_full
.got_p1:
    mov     ebx, 1
    jmp     .cp_base
.got_p2:
    mov     ebx, 2
    jmp     .cp_base
.got_p3:
    mov     ebx, 3
    jmp     .cp_base
.got_p4:
    mov     ebx, 4
.cp_base:
    mov     rcx, rax
    cmp     rcx, 255
    ja      .none
    lea     rsi, [rel df2_st_key_buf]
    lea     rdi, [rel df2_st_base_buf]
    cld
    rep     movsb
    mov     byte [rdi], 0

.base_ok:
    lea     rsi, [rel df2_st_base_buf]
    cmp     dword [rsi], 'laye'
    jne     .chk_glob
    cmp     word [rsi + 4], 'rs'
    jne     .chk_glob
    cmp     byte [rsi + 6], '.'
    jne     .chk_glob
    movzx   eax, byte [rsi + 7]
    sub     eax, '0'
    cmp     eax, 4
    ja      .none
    cmp     byte [rsi + 8], '.'
    jne     .none
    mov     r8d, eax
    lea     rdi, [rsi + 9]

    %macro DF2S_LSLOT 2
        lea     rsi, [rel %1]
        call    _df2s_streq
        test    eax, eax
        jz      %%no
        mov     ecx, r8d
        shl     ecx, 4
        add     ecx, %2
        shl     ecx, DS_SHIFT
        lea     rax, [rel df2_st_layers]
        add     rax, rcx
        mov     edx, ebx
        jmp     .rt
    %%no:
    %endmacro

    DF2S_LSLOT df2_st_l_anorm, DH_SL_ATTN_NORM
    DF2S_LSLOT df2_st_l_fnorm, DH_SL_FFN_NORM
    DF2S_LSLOT df2_st_l_qnorm, DH_SL_QNORM
    DF2S_LSLOT df2_st_l_knorm, DH_SL_KNORM
    DF2S_LSLOT df2_st_l_acb,   DH_SL_ATTN_CB
    DF2S_LSLOT df2_st_l_fcb,   DH_SL_FFN_CB
    DF2S_LSLOT df2_st_l_acp,   DH_SL_ATTN_CP
    DF2S_LSLOT df2_st_l_fcp,   DH_SL_FFN_CP
    DF2S_LSLOT df2_st_l_q,     DH_SL_Q
    DF2S_LSLOT df2_st_l_k,     DH_SL_K
    DF2S_LSLOT df2_st_l_v,     DH_SL_V
    DF2S_LSLOT df2_st_l_o,     DH_SL_O
    DF2S_LSLOT df2_st_l_gate,  DH_SL_GATE
    DF2S_LSLOT df2_st_l_up,    DH_SL_UP
    DF2S_LSLOT df2_st_l_down,  DH_SL_DOWN
    jmp     .none

.chk_glob:
    lea     rdi, [rel df2_st_base_buf]
    %macro DF2S_GSLOT 2
        lea     rsi, [rel %1]
        call    _df2s_streq
        test    eax, eax
        jz      %%no
        lea     rax, [rel df2_st_glob + (%2) * DS_SIZE]
        mov     edx, ebx
        jmp     .rt
    %%no:
    %endmacro

    DF2S_GSLOT df2_st_g_enc,   DF2_ST_ENC_NORM
    DF2S_GSLOT df2_st_g_out,   DF2_ST_OUT_NORM
    DF2S_GSLOT df2_st_g_fc,    DF2_ST_FC
    DF2S_GSLOT df2_st_g_shid,  DF2_ST_SEL_HID
    DF2S_GSLOT df2_st_g_spred, DF2_ST_SEL_PRED
    DF2S_GSLOT df2_st_g_ssucc, DF2_ST_SEL_SUCC

.none:
    xor     eax, eax
    xor     edx, edx
.rt:
    pop     r8
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Validate one safetensors slot descriptor (dtypes, exact shapes, & byte sizes)
;   _df2_st_chk_f32(rdi = ds_ptr, esi = expected_bytes, edx = is_conv_3d) -> eax = 0 ok, -1 err
;   _df2_st_chk_qmat(rdi = ds_ptr, esi = M, edx = K, ecx = expected_mode) -> eax = 0 ok, -1 err
; ----------------------------------------------------------------------------
_df2_st_chk_f32:
    cmp     word [rdi + DS_MASK], 1
    jne     .bad
    cmp     dword [rdi + DS_QKIND], DF2_QK_F32
    jne     .bad
    mov     eax, esi
    cmp     [rdi + DS_BYTES_A], rax
    jne     .bad
    test    edx, edx
    jnz     .chk_3d
    cmp     dword [rdi + DS_F_ND], 1
    jne     .bad
    shr     eax, 2
    cmp     [rdi + DS_F_D0], eax
    jne     .bad
    xor     eax, eax
    ret
.chk_3d:
    cmp     dword [rdi + DS_F_ND], 3
    jne     .bad
    cmp     dword [rdi + DS_F_D0], 2
    jne     .bad
    cmp     dword [rdi + DS_F_D1], 2
    jne     .bad
    cmp     dword [rdi + DS_F_D2], 5120
    jne     .bad
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

_df2_st_chk_qmat:
    cmp     [rdi + DS_M], esi
    jne     .bad
    cmp     [rdi + DS_K], edx
    jne     .bad
    cmp     [rdi + DS_QKIND], ecx
    jne     .bad
    mov     eax, esi
    imul    rax, rdx
    cmp     ecx, DF2_QK_VFP6
    je      .vfp6
    cmp     ecx, DF2_QK_FP8
    je      .fp8
    ; DF2_QK_I8G64 (codebook): qweight [M, K] I8 + scales [M, K/64] F16
    cmp     word [rdi + DS_MASK], 5
    jne     .bad
    cmp     word [rdi + DS_SC_DT], DF2_DT_F16
    jne     .bad
    cmp     dword [rdi + DS_S_ND], 2
    jne     .bad
    cmp     [rdi + DS_S_D0], esi
    jne     .bad
    mov     r8d, edx
    shr     r8d, 6
    cmp     [rdi + DS_S_D1], r8d
    jne     .bad
    cmp     [rdi + DS_BYTES_A], rax
    jne     .bad
    shr     rax, 5                              ; M * (K/64) * 2
    cmp     [rdi + DS_BYTES_S], rax
    jne     .bad
    xor     eax, eax
    ret
.vfp6:
    ; VFP6: lo4 [M, K/8] U32 + hi2 [M, K/16] U32 + scales [M, K/64] F16
    cmp     word [rdi + DS_MASK], 7
    jne     .bad
    cmp     word [rdi + DS_SC_DT], DF2_DT_F16
    jne     .bad
    cmp     [rdi + DS_B_M], esi
    jne     .bad
    mov     r8d, edx
    shr     r8d, 4
    cmp     [rdi + DS_B_K], r8d
    jne     .bad
    cmp     dword [rdi + DS_S_ND], 2
    jne     .bad
    cmp     [rdi + DS_S_D0], esi
    jne     .bad
    mov     r8d, edx
    shr     r8d, 6
    cmp     [rdi + DS_S_D1], r8d
    jne     .bad
    mov     r8, rax
    shr     r8, 1                               ; M * K / 2 (lo4)
    cmp     [rdi + DS_BYTES_A], r8
    jne     .bad
    shr     r8, 1                               ; M * K / 4 (hi2)
    cmp     [rdi + DS_BYTES_B], r8
    jne     .bad
    shr     r8, 3                               ; M * K / 32 (F16 scales)
    cmp     [rdi + DS_BYTES_S], r8
    jne     .bad
    xor     eax, eax
    ret
.fp8:
    ; FP8: qweight [M, K] U8 + scales [M] (or [M, 1]) F32/F16
    cmp     word [rdi + DS_MASK], 5
    jne     .bad
    cmp     [rdi + DS_BYTES_A], rax
    jne     .bad
    cmp     [rdi + DS_S_D0], esi
    jne     .bad
    cmp     dword [rdi + DS_S_ND], 1
    je      .fp8_sh_ok
    cmp     dword [rdi + DS_S_ND], 2
    jne     .bad
    cmp     dword [rdi + DS_S_D1], 1
    jne     .bad
.fp8_sh_ok:
    mov     r8d, esi
    movzx   r9d, word [rdi + DS_SC_DT]
    cmp     dword [rel df2_fp8_scale_is_f16], 0
    jne     .fp8_f16
    cmp     r9d, DF2_DT_F32
    jne     .bad
    shl     r8, 2                               ; M * 4
    cmp     [rdi + DS_BYTES_S], r8
    jne     .bad
    xor     eax, eax
    ret
.fp8_f16:
    cmp     r9d, DF2_DT_F16
    jne     .bad
    shl     r8, 1                               ; M * 2
    cmp     [rdi + DS_BYTES_S], r8
    jne     .bad
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; df2_st_load_dir(rdi = dir_cstr) -> rax = 0 ok, -1 err
; ----------------------------------------------------------------------------
df2_st_load_dir:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r14, rdi
    call    _df2_release_mmap
    mov     rdi, r14

    call    _df2_st_try_config
    test    rax, rax
    js      .err

    lea     rdi, [rel df2_st_path_buf]
    mov     rsi, r14
    lea     rdx, [rel df2_st_f_sh1]
    call    _df2s_join_path
    test    rax, rax
    js      .err
    lea     rdi, [rel df2_st_path_buf]
    call    sys_openat_ro
    test    rax, rax
    jns     .opened

    lea     rdi, [rel df2_st_path_buf]
    mov     rsi, r14
    lea     rdx, [rel df2_st_f_sh0]
    call    _df2s_join_path
    test    rax, rax
    js      .err
    lea     rdi, [rel df2_st_path_buf]
    call    sys_openat_ro
    test    rax, rax
    js      .err

.opened:
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [rel df2_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .err_cl
    mov     r13, [rel df2_stat_buf + 48]
    cmp     r13, 24
    jb      .err_cl
    mov     [rel df2_mmap_size], r13
    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    cmp     rax, -4096
    ja      .err_cl
    mov     [rel df2_mmap_base], rax
    mov     rbx, rax
    lea     eax, [r12 + 1]
    mov     [rel df2_mmap_fd_p1], eax

    mov     rdi, rbx
    mov     rsi, r13
    call    df2_st_load_mapped
    test    rax, rax
    jns     .ret
    call    _df2_release_mmap
    mov     rax, -1
    jmp     .ret

.err_cl:
    mov     rdi, r12
    call    sys_close
.err:
    lea     rdi, [rel df2_st_msg_err]
    call    sys_write_str
    mov     rax, -1
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; df2_st_load_mapped(rdi = mmap_base, rsi = mmap_size) -> rax = 0 ok, -1 err
; ----------------------------------------------------------------------------
df2_st_load_mapped:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88

    mov     r12, rdi
    mov     r13, rsi
    cmp     r13, 16
    jb      .err
    mov     rax, [r12]
    cmp     rax, 2
    jb      .err
    cmp     rax, 0x1000000
    ja      .err
    lea     rcx, [rax + 8]
    cmp     rcx, r13
    ja      .err

    lea     r15, [r12 + rcx]
    mov     [rel df2_data_base], r15
    mov     rdx, r13
    sub     rdx, rcx
    mov     [rel df2_st_data_lim], rdx

    cld
    lea     rdi, [rel df2_st_glob]
    xor     eax, eax
    mov     ecx, (6 * DS_SIZE) / 8
    rep     stosq
    lea     rdi, [rel df2_st_layers]
    mov     ecx, (5 * 16 * DS_SIZE) / 8
    rep     stosq

    lea     rsi, [r12 + 8]
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '{'
    jne     .err
    inc     rsi

.top_lp:
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '}'
    je      .top_done

    lea     rdi, [rel df2_st_key_buf]
    mov     edx, 256
    call    _df2j_str
    test    rax, rax
    js      .err

    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ':'
    jne     .err
    inc     rsi

    lea     rdi, [rel df2_st_key_buf]
    push    rsi
    lea     rsi, [rel df2_st_k_meta]
    call    _df2s_streq
    pop     rsi
    test    eax, eax
    jz      .parse_tensor
    xor     ecx, ecx
    call    _df2j_skip
    test    rax, rax
    js      .err
    jmp     .top_sep

.parse_tensor:
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '{'
    jne     .err
    inc     rsi

    mov     dword [rsp + 0], DF2_DT_NONE
    mov     dword [rsp + 4], 0
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0
    mov     qword [rsp + 32], 0
    mov     qword [rsp + 40], 0
    mov     qword [rsp + 48], 0
    mov     dword [rsp + 56], 0

.fld_lp:
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '}'
    je      .fld_done

    lea     rdi, [rel df2_st_fld_buf]
    mov     edx, 64
    call    _df2j_str
    test    rax, rax
    js      .err
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ':'
    jne     .err
    inc     rsi

    lea     rdi, [rel df2_st_fld_buf]
    push    rsi
    lea     rsi, [rel df2_st_k_dt]
    call    _df2s_streq
    pop     rsi
    test    eax, eax
    jz      .chk_shape
    lea     rdi, [rel df2_st_val_buf]
    mov     edx, 32
    call    _df2j_str
    test    rax, rax
    js      .err
    lea     rdi, [rel df2_st_val_buf]
    push    rsi
    xor     ecx, ecx
    lea     rsi, [rel df2_st_dt_f32]
    call    _df2s_streq
    test    eax, eax
    jnz     .dt_f32
    lea     rsi, [rel df2_st_dt_f16]
    call    _df2s_streq
    test    eax, eax
    jnz     .dt_f16
    lea     rsi, [rel df2_st_dt_u8]
    call    _df2s_streq
    test    eax, eax
    jnz     .dt_u8
    lea     rsi, [rel df2_st_dt_i8]
    call    _df2s_streq
    test    eax, eax
    jnz     .dt_i8
    lea     rsi, [rel df2_st_dt_u32]
    call    _df2s_streq
    test    eax, eax
    jnz     .dt_u32
    jmp     .dt_done
.dt_f32: mov ecx, DF2_DT_F32
    jmp .dt_done
.dt_f16: mov ecx, DF2_DT_F16
    jmp .dt_done
.dt_u8:  mov ecx, DF2_DT_U8
    jmp .dt_done
.dt_i8:  mov ecx, DF2_DT_I8
    jmp .dt_done
.dt_u32: mov ecx, DF2_DT_U32
.dt_done:
    pop     rsi
    mov     [rsp + 0], ecx
    jmp     .fld_sep

.chk_shape:
    lea     rdi, [rel df2_st_fld_buf]
    push    rsi
    lea     rsi, [rel df2_st_k_sh]
    call    _df2s_streq
    pop     rsi
    test    eax, eax
    jz      .chk_off
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '['
    jne     .err
    inc     rsi
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ']'
    je      .sh_end
.sh_lp:
    call    _df2j_u64
    test    edx, edx
    jz      .err
    cmp     rax, 0x7fffffff
    ja      .err
    mov     ecx, [rsp + 4]
    cmp     ecx, 4
    jae     .err
    mov     [rsp + 8 + rcx*8], rax
    inc     dword [rsp + 4]
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ','
    je      .sh_comma
    cmp     byte [rsi], ']'
    je      .sh_end
    jmp     .err
.sh_comma:
    inc     rsi
    jmp     .sh_lp
.sh_end:
    inc     rsi
    jmp     .fld_sep

.chk_off:
    lea     rdi, [rel df2_st_fld_buf]
    push    rsi
    lea     rsi, [rel df2_st_k_off]
    call    _df2s_streq
    pop     rsi
    test    eax, eax
    jz      .fld_skip
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], '['
    jne     .err
    inc     rsi
    call    _df2j_u64
    test    edx, edx
    jz      .err
    mov     [rsp + 40], rax
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ','
    jne     .err
    inc     rsi
    call    _df2j_u64
    test    edx, edx
    jz      .err
    mov     [rsp + 48], rax
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ']'
    jne     .err
    inc     rsi
    mov     dword [rsp + 56], 1
    jmp     .fld_sep

.fld_skip:
    xor     ecx, ecx
    call    _df2j_skip
    test    rax, rax
    js      .err

.fld_sep:
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ','
    jne     .fld_lp
    inc     rsi
    jmp     .fld_lp

.fld_done:
    inc     rsi
    cmp     dword [rsp + 56], 1
    jne     .err
    mov     rax, [rsp + 40]
    mov     rcx, [rsp + 48]
    cmp     rax, rcx
    ja      .err
    cmp     rcx, [rel df2_st_data_lim]
    ja      .err
    sub     rcx, rax
    add     rax, [rel df2_data_base]
    mov     r8, rax
    mov     r9, rcx

    call    _df2_st_classify
    test    rax, rax
    jz      .top_sep
    mov     rbx, rax
    mov     ebp, [rsp + 0]

    test    edx, edx
    jz      .rec_f32
    cmp     edx, 1
    je      .rec_lo4
    cmp     edx, 2
    je      .rec_hi2
    cmp     edx, 3
    je      .rec_qw
    cmp     ebp, DF2_DT_F32
    je      .rec_sc_ok
    cmp     ebp, DF2_DT_F16
    jne     .err
.rec_sc_ok:
    test    word [rbx + DS_MASK], 4
    jnz     .err
    mov     eax, [rsp + 4]
    cmp     eax, 1
    jb      .err
    cmp     eax, 2
    ja      .err
    mov     [rbx + DS_S_ND], eax
    mov     eax, [rsp + 8]
    mov     [rbx + DS_S_D0], eax
    mov     eax, [rsp + 16]
    mov     [rbx + DS_S_D1], eax
    mov     [rbx + DS_DATA_S], r8
    mov     [rbx + DS_BYTES_S], r9
    mov     [rbx + DS_SC_DT], bp
    or      word [rbx + DS_MASK], 4
    jmp     .top_sep

.rec_f32:
    test    word [rbx + DS_MASK], 1
    jnz     .err
    cmp     ebp, DF2_DT_F32
    jne     .err
    mov     eax, [rsp + 4]
    mov     [rbx + DS_F_ND], eax
    mov     eax, [rsp + 8]
    mov     [rbx + DS_F_D0], eax
    mov     eax, [rsp + 16]
    mov     [rbx + DS_F_D1], eax
    mov     eax, [rsp + 24]
    mov     [rbx + DS_F_D2], eax
    mov     [rbx + DS_DATA_A], r8
    mov     [rbx + DS_BYTES_A], r9
    mov     dword [rbx + DS_QKIND], DF2_QK_F32
    or      word [rbx + DS_MASK], 1
    jmp     .top_sep

.rec_lo4:
    test    word [rbx + DS_MASK], 1
    jnz     .err
    cmp     ebp, DF2_DT_U32
    jne     .err
    cmp     dword [rsp + 4], 2
    jne     .err
    mov     ecx, [rsp + 16]
    cmp     ecx, 0x0fffffff
    ja      .err
    mov     [rbx + DS_DATA_A], r8
    mov     [rbx + DS_BYTES_A], r9
    mov     eax, [rsp + 8]
    shl     ecx, 3
    mov     [rbx + DS_M], eax
    mov     [rbx + DS_K], ecx
    mov     dword [rbx + DS_QKIND], DF2_QK_VFP6
    or      word [rbx + DS_MASK], 1
    jmp     .top_sep

.rec_hi2:
    test    word [rbx + DS_MASK], 2
    jnz     .err
    cmp     ebp, DF2_DT_U32
    jne     .err
    cmp     dword [rsp + 4], 2
    jne     .err
    mov     eax, [rsp + 8]
    mov     ecx, [rsp + 16]
    mov     [rbx + DS_B_M], eax
    mov     [rbx + DS_B_K], ecx
    mov     [rbx + DS_DATA_B], r8
    mov     [rbx + DS_BYTES_B], r9
    or      word [rbx + DS_MASK], 2
    jmp     .top_sep

.rec_qw:
    test    word [rbx + DS_MASK], 1
    jnz     .err
    cmp     dword [rsp + 4], 2
    jne     .err
    mov     [rbx + DS_DATA_A], r8
    mov     [rbx + DS_BYTES_A], r9
    mov     eax, [rsp + 8]
    mov     ecx, [rsp + 16]
    mov     [rbx + DS_M], eax
    mov     [rbx + DS_K], ecx
    cmp     ebp, DF2_DT_U8
    je      .rec_qw_fp8
    cmp     ebp, DF2_DT_I8
    jne     .err
    mov     dword [rbx + DS_QKIND], DF2_QK_I8G64
    or      word [rbx + DS_MASK], 1
    jmp     .top_sep
.rec_qw_fp8:
    mov     dword [rbx + DS_QKIND], DF2_QK_FP8
    or      word [rbx + DS_MASK], 1

.top_sep:
    call    _df2j_ws
    cmp     rsi, r15
    jae     .err
    cmp     byte [rsi], ','
    jne     .top_lp
    inc     rsi
    jmp     .top_lp

.top_done:
    lea     rdi, [rel df2_st_glob + DF2_ST_FC * DS_SIZE]
    mov     ecx, [rdi + DS_QKIND]
    cmp     ecx, DF2_QK_VFP6
    je      .mode_vfp6
    cmp     ecx, DF2_QK_FP8
    jne     .err
    mov     dword [rel df2_mode], DF2_MODE_FP8
    xor     eax, eax
    cmp     word [rdi + DS_SC_DT], DF2_DT_F16
    sete    al
    mov     [rel df2_fp8_scale_is_f16], eax
    jmp     .validate_all
.mode_vfp6:
    mov     dword [rel df2_mode], DF2_MODE_VFP6
    mov     dword [rel df2_fp8_scale_is_f16], 0

.validate_all:
    mov     r14d, [rel df2_mode]

    lea     rdi, [rel df2_st_glob + DF2_ST_ENC_NORM * DS_SIZE]
    mov     esi, 20480
    xor     edx, edx
    call    _df2_st_chk_f32
    test    eax, eax
    js      .err
    lea     rdi, [rel df2_st_glob + DF2_ST_OUT_NORM * DS_SIZE]
    mov     esi, 20480
    xor     edx, edx
    call    _df2_st_chk_f32
    test    eax, eax
    js      .err
    lea     rdi, [rel df2_st_glob + DF2_ST_FC * DS_SIZE]
    mov     esi, 5120
    mov     edx, 25600
    mov     ecx, r14d
    call    _df2_st_chk_qmat
    test    eax, eax
    js      .err
    lea     rdi, [rel df2_st_glob + DF2_ST_SEL_HID * DS_SIZE]
    mov     esi, 256
    mov     edx, 5120
    mov     ecx, r14d
    call    _df2_st_chk_qmat
    test    eax, eax
    js      .err
    lea     rdi, [rel df2_st_glob + DF2_ST_SEL_PRED * DS_SIZE]
    mov     esi, 248320
    mov     edx, 256
    mov     ecx, DF2_QK_I8G64
    call    _df2_st_chk_qmat
    test    eax, eax
    js      .err
    lea     rdi, [rel df2_st_glob + DF2_ST_SEL_SUCC * DS_SIZE]
    mov     esi, 248320
    mov     edx, 256
    mov     ecx, DF2_QK_I8G64
    call    _df2_st_chk_qmat
    test    eax, eax
    js      .err

    xor     ebx, ebx
.vl_lp:
    mov     eax, ebx
    shl     eax, DS_LAYER_SHIFT
    lea     rbp, [rel df2_st_layers]
    add     rbp, rax

    %macro VL_F32 3
        lea     rdi, [rbp + (%1) * DS_SIZE]
        mov     esi, %2
        mov     edx, %3
        call    _df2_st_chk_f32
        test    eax, eax
        js      .err
    %endmacro
    %macro VL_QMAT 3
        lea     rdi, [rbp + (%1) * DS_SIZE]
        mov     esi, %2
        mov     edx, %3
        mov     ecx, r14d
        call    _df2_st_chk_qmat
        test    eax, eax
        js      .err
    %endmacro

    VL_F32  DH_SL_ATTN_NORM, 20480, 0
    VL_F32  DH_SL_FFN_NORM,  20480, 0
    VL_F32  DH_SL_QNORM,     512,   0
    VL_F32  DH_SL_KNORM,     512,   0
    VL_F32  DH_SL_ATTN_CB,   81920, 1
    VL_F32  DH_SL_FFN_CB,    81920, 1

    VL_QMAT DH_SL_ATTN_CP,   1280,  5120
    VL_QMAT DH_SL_FFN_CP,    1280,  5120
    VL_QMAT DH_SL_Q,         4096,  5120
    VL_QMAT DH_SL_K,         1024,  5120
    VL_QMAT DH_SL_V,         1024,  5120
    VL_QMAT DH_SL_O,         5120,  4096
    VL_QMAT DH_SL_GATE,      17408, 5120
    VL_QMAT DH_SL_UP,        17408, 5120
    VL_QMAT DH_SL_DOWN,      5120,  17408

    inc     ebx
    cmp     ebx, 5
    jl      .vl_lp

    mov     dword [rel df2_enabled], 1

    lea     rdi, [rel df2_st_msg_ok1]
    call    sys_write_str
    lea     rdi, [rel df2_st_m_vfp6]
    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .pm_ok
    lea     rdi, [rel df2_st_m_fp8]
.pm_ok:
    call    sys_write_str
    lea     rdi, [rel df2_st_msg_ok2]
    call    sys_write_str
    mov     edi, [rel df2_mask_tok]
    call    sys_print_u64
    lea     rdi, [rel df2_msg_end]
    call    sys_write_str
    xor     eax, eax
    jmp     .ret

.err:
    mov     dword [rel df2_mode], DF2_MODE_Q8_0
    mov     dword [rel df2_fp8_scale_is_f16], 0
    mov     dword [rel df2_enabled], 0
    lea     rdi, [rel df2_st_msg_err]
    call    sys_write_str
    mov     rax, -1
.ret:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Host-side RD32 Tile Packer & Uploader for VFP6 (6400 B) and FP8 (8192 B)
; df2_st_pack_upload(edi = rank, rsi = ds_ptr, edx = shard_mode, rcx = dst_va_or_0)
;   -> rax = dst_va (0 on err), rdx = total_bytes_written
; ----------------------------------------------------------------------------
df2_st_pack_upload:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136

    mov     r8d, edi
    mov     r9,  rsi
    mov     r10d, edx
    mov     r11, rcx

    mov     rax, [r9 + DS_DATA_A]
    mov     [rsp + 0], rax
    mov     rax, [r9 + DS_DATA_B]
    mov     [rsp + 8], rax
    mov     rax, [r9 + DS_DATA_S]
    mov     [rsp + 16], rax

    mov     eax, [r9 + DS_M]
    mov     ecx, [r9 + DS_K]

    cmp     dword [rel df2_mode], DF2_MODE_VFP6
    jne     .st_fp8
    mov     edx, ecx
    shr     edx, 1
    mov     [rsp + 24], rdx
    shr     edx, 1
    mov     [rsp + 32], rdx
    shr     edx, 3
    mov     [rsp + 40], rdx
    mov     dword [rsp + 96], 6400
    jmp     .st_ok
.st_fp8:
    mov     edx, ecx
    mov     [rsp + 24], rdx
    mov     qword [rsp + 32], 0
    mov     qword [rsp + 40], 0
    mov     dword [rsp + 96], 8192
.st_ok:

    xor     ebx, ebx
    xor     ebp, ebp
    cmp     r10d, DF2_SH_ROW_HALF
    je      .sh_rh
    cmp     r10d, DF2_SH_COL_HALF
    je      .sh_ch
    jmp     .sh_done
.sh_rh:
    shr     eax, 1
    test    r8d, r8d
    jz      .sh_done
    mov     ebx, eax
    jmp     .sh_done
.sh_ch:
    shr     ecx, 1
    test    r8d, r8d
    jz      .sh_done
    mov     ebp, ecx
    shr     ebp, 8
.sh_done:
    shr     eax, 5
    shr     ecx, 8
    mov     [rsp + 80], eax
    mov     [rsp + 84], ecx
    mov     [rsp + 88], ebx
    mov     [rsp + 92], ebp

    imul    rax, rcx
    mov     edx, [rsp + 96]
    imul    rax, rdx
    mov     [rsp + 72], rax

    test    r11, r11
    jnz     .have_va
    mov     edi, r8d
    mov     rsi, rax
    call    df2_slab_alloc
    mov     r11, rax
    test    r11, r11
    jz      .fail
.have_va:
    mov     [rsp + 48], r11
    mov     [rsp + 56], r11
    mov     qword [rsp + 64], 0

    mov     dword [rsp + 100], 0
.bm_lp:
    mov     eax, [rsp + 100]
    cmp     eax, [rsp + 80]
    jae     .flush_final
    shl     eax, 5
    add     eax, [rsp + 88]
    mov     [rsp + 108], eax

    mov     dword [rsp + 104], 0
.sb_lp:
    mov     eax, [rsp + 104]
    cmp     eax, [rsp + 84]
    jae     .bm_nxt

    mov     rax, [rsp + 64]
    mov     edx, [rsp + 96]
    lea     rcx, [rax + rdx]
    cmp     rcx, DF2_ST_STAGE_FLUSH
    jbe     .no_flush
    sfence
    mov     rdi, [rsp + 56]
    mov     rsi, [rel df2_stage_va]
    mov     rdx, rax
    call    gpu_dma_copy
    mov     rax, [rsp + 64]
    add     [rsp + 56], rax
    mov     qword [rsp + 64], 0
.no_flush:
    mov     rax, [rel df2_stage_va]
    add     rax, [rsp + 64]
    mov     [rsp + 112], rax

    cmp     dword [rel df2_mode], DF2_MODE_VFP6
    jne     .pack_fp8

    ; --- Pack ONE VFP6 RD32 Tile (6,400 B) ---
    xor     r12d, r12d
.v_sub:
    cmp     r12d, 8
    jae     .v_sc
    mov     r13d, [rsp + 104]
    add     r13d, [rsp + 92]
    shl     r13d, 3
    add     r13d, r12d
    mov     r14, r13
    shl     r14, 4
    add     r14, [rsp + 0]
    mov     r15, r13
    shl     r15, 3
    add     r15, [rsp + 8]

    imul    eax, r12d, 768
    mov     rdi, [rsp + 112]
    add     rdi, rax
    lea     rsi, [rdi + 512]
    mov     r8,  [rsp + 24]
    mov     r9,  [rsp + 32]
    mov     ebp, [rsp + 108]
    lea     r10, [rel df2_wrow_lut]
    xor     ebx, ebx
.v_slot:
    movzx   eax, byte [r10 + rbx]
    add     eax, ebp
    mov     rcx, rax
    imul    rcx, r8
    movdqu  xmm0, [r14 + rcx]
    movdqu  [rdi], xmm0
    imul    rax, r9
    mov     rcx, [r15 + rax]
    mov     [rsi + rbx*8], rcx
    add     rdi, 16
    inc     ebx
    cmp     ebx, 32
    jb      .v_slot
    inc     r12d
    jmp     .v_sub

.v_sc:
    mov     rdi, [rsp + 112]
    add     rdi, 6144
    mov     r8,  [rsp + 40]
    mov     ebp, [rsp + 108]
    lea     r10, [rel df2_wrow_lut]
    xor     r12d, r12d
.v_grp:
    cmp     r12d, 4
    jae     .tile_done
    mov     r13d, [rsp + 104]
    add     r13d, [rsp + 92]
    shl     r13d, 2
    add     r13d, r12d
    mov     r14, r13
    shl     r14, 1
    add     r14, [rsp + 16]
    xor     ebx, ebx
.v_sc_slot:
    movzx   eax, byte [r10 + rbx]
    add     eax, ebp
    imul    rax, r8
    movzx   edx, word [r14 + rax]
    mov     [rdi + rbx*2], dx
    inc     ebx
    cmp     ebx, 32
    jb      .v_sc_slot
    add     rdi, 64
    inc     r12d
    jmp     .v_grp

    ; --- Pack ONE FP8-E4M3 RD32 Tile (8,192 B) ---
.pack_fp8:
    xor     r12d, r12d
.f_sub:
    cmp     r12d, 8
    jae     .tile_done
    mov     r13d, [rsp + 104]
    add     r13d, [rsp + 92]
    shl     r13d, 3
    add     r13d, r12d
    mov     r14, r13
    shl     r14, 5
    add     r14, [rsp + 0]

    mov     eax, r12d
    shl     eax, 10
    mov     rdi, [rsp + 112]
    add     rdi, rax
    mov     r8,  [rsp + 24]
    mov     ebp, [rsp + 108]
    lea     r10, [rel df2_wrow_lut]
    xor     ebx, ebx
.f_slot:
    movzx   eax, byte [r10 + rbx]
    add     eax, ebp
    imul    rax, r8
    movdqu  xmm0, [r14 + rax]
    movdqu  xmm1, [r14 + rax + 16]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    add     rdi, 32
    inc     ebx
    cmp     ebx, 32
    jb      .f_slot
    inc     r12d
    jmp     .f_sub

.tile_done:
    mov     eax, [rsp + 96]
    add     [rsp + 64], rax
    inc     dword [rsp + 104]
    jmp     .sb_lp

.bm_nxt:
    inc     dword [rsp + 100]
    jmp     .bm_lp

.flush_final:
    mov     rdx, [rsp + 64]
    test    rdx, rdx
    jz      .ok
    sfence
    mov     rdi, [rsp + 56]
    mov     rsi, [rel df2_stage_va]
    call    gpu_dma_copy
.ok:
    mov     rax, [rsp + 48]
    mov     rdx, [rsp + 72]
    jmp     .ret
.fail:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Upload contiguous FP8 row scales (F32 or F16 S_eff)
; df2_st_upload_fp8_scales(edi = rank, rsi = ds_ptr, edx = shard_mode, rcx = dst_va_or_0)
;   -> rax = dst_va (0 on err), rdx = nbytes
; ----------------------------------------------------------------------------
df2_st_upload_fp8_scales:
    push    rbx
    push    r12
    push    r13
    mov     r8d, edi
    mov     r9,  rsi
    mov     r10d, edx
    mov     rbx, rcx

    mov     eax, [r9 + DS_M]
    xor     edx, edx
    cmp     r10d, DF2_SH_ROW_HALF
    jne     .m_ok
    shr     eax, 1
    test    r8d, r8d
    jz      .m_ok
    mov     edx, eax
.m_ok:
    mov     ecx, 2
    cmp     dword [rel df2_fp8_scale_is_f16], 0
    je      .sh_ok
    mov     ecx, 1
.sh_ok:
    mov     r12, rax
    shl     r12, cl
    mov     r13, rdx
    shl     r13, cl
    add     r13, [r9 + DS_DATA_S]

    test    rbx, rbx
    jnz     .have_va
    mov     edi, r8d
    mov     rsi, r12
    call    df2_slab_alloc
    mov     rbx, rax
    test    rbx, rbx
    jz      .fail
.have_va:
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r12
    call    df2_dma_stream
    mov     rax, rbx
    mov     rdx, r12
    jmp     .rt
.fail:
    xor     eax, eax
    xor     edx, edx
.rt:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Upload F32 tensor from DS descriptor
; df2_st_upload_f32(edi = rank, rsi = ds_ptr) -> rax = dst_va (0 on err)
; ----------------------------------------------------------------------------
df2_st_upload_f32:
    push    rbx
    push    r12
    mov     r12, rsi
    mov     rbx, [r12 + DS_BYTES_A]
    mov     rsi, rbx
    call    df2_slab_alloc
    test    rax, rax
    jz      .rt
    push    rax
    mov     rdi, rax
    mov     rsi, [r12 + DS_DATA_A]
    mov     rdx, rbx
    call    df2_dma_stream
    pop     rax
.rt:
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Upload INT8 g=64 codebook [248320, 256] bit-exact as Planar Q8_0:
;   +0          : qweight [248320, 256] I8  (63,569,920 B)
;   +63,569,920 : scales  [248320, 8]   F16 ( 3,973,120 B; each g=64 F16 duplicated x2!)
; df2_st_upload_codebook(edi = rank, rsi = ds_ptr, rdx = dst_va_or_0) -> rax = dst_va
; ----------------------------------------------------------------------------
df2_st_upload_codebook:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     rbx, rdx

    test    rbx, rbx
    jnz     .have_dst
    mov     rsi, 67543040
    call    df2_slab_alloc
    mov     rbx, rax
    test    rbx, rbx
    jz      .rt
.have_dst:
    mov     rdi, rbx
    mov     rsi, [r12 + DS_DATA_A]
    mov     rdx, 63569920
    call    df2_dma_stream

    mov     r8, [r12 + DS_DATA_S]
    mov     r9, [rel df2_stage_va]
    mov     rcx, 993280
.exp_lp:
    movzx   eax, word [r8]
    mov     edx, eax
    shl     edx, 16
    or      eax, edx
    mov     [r9], eax
    add     r8, 2
    add     r9, 4
    dec     rcx
    jnz     .exp_lp
    sfence

    lea     rdi, [rbx + 63569920]
    mov     rsi, [rel df2_stage_va]
    mov     rdx, 3973120
    call    gpu_dma_copy
    mov     rax, rbx
.rt:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; df2_st_upload_weights() -> rax = 0 ok, -1 err
; ----------------------------------------------------------------------------
df2_st_upload_weights:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    call    q38_get_stage_va
    mov     [rel df2_stage_va], rax

    xor     r12d, r12d
.rank_lp:
    mov     edi, r12d
    cmp     dword [rel df2_tp1_upload], 0
    je      .rank_gpu_set
    xor     edi, edi
.rank_gpu_set:
    call    gpu_set_active

    cmp     dword [rel df2_mode], DF2_MODE_FP8
    je      .sz_fp8
    mov     rdi, DF2_VFP6_SLAB0_BYTES
    test    r12d, r12d
    jz      .sz_ok
    mov     rdi, DF2_VFP6_SLAB1_BYTES
    cmp     dword [rel df2_tp1_upload], 0
    je      .sz_ok
    mov     rdi, DF2_VFP6_SLAB1_TP1_BYTES
    jmp     .sz_ok
.sz_fp8:
    mov     rdi, DF2_FP8_SLAB0_BYTES
    test    r12d, r12d
    jz      .sz_ok
    mov     rdi, DF2_FP8_SLAB1_BYTES
    cmp     dword [rel df2_tp1_upload], 0
    je      .sz_ok
    mov     rdi, DF2_FP8_SLAB1_TP1_BYTES
.sz_ok:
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

    ; 1. Global F32 norms + contiguous [5, 128] k_norm table
    ;    In TP=1 half 1 (r12d == 1), alias half 0 pointers directly (0 B duplicated)!
    test    r12d, r12d
    jz      .glob_f32_up
    cmp     dword [rel df2_tp1_upload], 0
    je      .glob_f32_up
    mov     rax, [rel df2_gpu_enc_norm]
    mov     [rel df2_gpu_enc_norm + 8], rax
    mov     rax, [rel df2_gpu_out_norm]
    mov     [rel df2_gpu_out_norm + 8], rax
    mov     rax, [rel df2_gpu_knorm_5l]
    mov     [rel df2_gpu_knorm_5l + 8], rax
    xor     r13d, r13d
.kn_tp1_lp:
    mov     eax, r13d
    shl     eax, 4
    add     eax, DF2_G_KNORM
    lea     rcx, [rel df2_gpu_layers]
    mov     r14, [rcx + rax*8]
    add     eax, (5 * 16)
    mov     [rcx + rax*8], r14
    inc     r13d
    cmp     r13d, 5
    jl      .kn_tp1_lp
    jmp     .glob_f32_done
.glob_f32_up:
    mov     edi, r12d
    lea     rsi, [rel df2_st_glob + DF2_ST_ENC_NORM * DS_SIZE]
    call    df2_st_upload_f32
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_enc_norm]
    mov     [rcx + r12*8], rax

    mov     edi, r12d
    lea     rsi, [rel df2_st_glob + DF2_ST_OUT_NORM * DS_SIZE]
    call    df2_st_upload_f32
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_out_norm]
    mov     [rcx + r12*8], rax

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
    shl     eax, DS_SHIFT
    lea     rsi, [rel df2_st_layers]
    mov     rsi, [rsi + rax + DS_DATA_A]
    mov     rdi, r14
    mov     rdx, 512
    call    df2_dma_stream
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
.glob_f32_done:

    ; 2. fc ([5120, 12800], SH_COL_HALF)
    mov     edi, r12d
    lea     rsi, [rel df2_st_glob + DF2_ST_FC * DS_SIZE]
    mov     edx, DF2_SH_COL_HALF
    xor     ecx, ecx
    call    df2_st_pack_upload
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_fc]
    mov     [rcx + r12*8], rax
    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .fc_nosc
    mov     edi, r12d
    lea     rsi, [rel df2_st_glob + DF2_ST_FC * DS_SIZE]
    mov     edx, DF2_SH_COL_HALF
    xor     ecx, ecx
    call    df2_st_upload_fp8_scales
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_fc_sc]
    mov     [rcx + r12*8], rax
.fc_nosc:

    ; 3. Fused df2_5l_kv ([5120, 5120] = 5L x [K_half(512), V_half(512)], SH_ROW_HALF)
    mov     rsi, (160 * 20 * 6400)
    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .kv5_alloc
    mov     rsi, (160 * 20 * 8192)
.kv5_alloc:
    mov     edi, r12d
    call    df2_slab_alloc
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_5l_kv]
    mov     [rcx + r12*8], rax
    mov     r14, rax

    xor     r15d, r15d
    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .kv5_loop_init
    mov     rsi, (5120 * 4)
    cmp     dword [rel df2_fp8_scale_is_f16], 0
    je      .kv5_sc_alloc
    mov     rsi, (5120 * 2)
.kv5_sc_alloc:
    mov     edi, r12d
    call    df2_slab_alloc
    test    rax, rax
    jz      .up_err
    lea     rcx, [rel df2_gpu_5l_kv_sc]
    mov     [rcx + r12*8], rax
    mov     r15, rax

.kv5_loop_init:
    xor     r13d, r13d
.kv5_lp:
    mov     eax, r13d
    shl     eax, 4
    add     eax, DH_SL_K
    shl     eax, DS_SHIFT
    lea     rbx, [rel df2_st_layers]
    add     rbx, rax
    mov     edi, r12d
    mov     rsi, rbx
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, r14
    call    df2_st_pack_upload
    test    rax, rax
    jz      .up_err
    add     r14, rdx
    test    r15, r15
    jz      .kv5_v
    mov     edi, r12d
    mov     rsi, rbx
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, r15
    call    df2_st_upload_fp8_scales
    test    rax, rax
    jz      .up_err
    add     r15, rdx
.kv5_v:
    mov     eax, r13d
    shl     eax, 4
    add     eax, DH_SL_V
    shl     eax, DS_SHIFT
    lea     rbx, [rel df2_st_layers]
    add     rbx, rax
    mov     edi, r12d
    mov     rsi, rbx
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, r14
    call    df2_st_pack_upload
    test    rax, rax
    jz      .up_err
    add     r14, rdx
    test    r15, r15
    jz      .kv5_nxt
    mov     edi, r12d
    mov     rsi, rbx
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, r15
    call    df2_st_upload_fp8_scales
    test    rax, rax
    jz      .up_err
    add     r15, rdx
.kv5_nxt:
    inc     r13d
    cmp     r13d, 5
    jl      .kv5_lp

    ; 4. Per-layer weights (l = 0..4)
    xor     r13d, r13d
.lay_lp:
    mov     eax, r12d
    imul    eax, 5
    add     eax, r13d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax
    lea     rbp, [rel df2_gpu_layers_sc]
    add     rbp, rax

    mov     eax, r13d
    shl     eax, DS_LAYER_SHIFT
    lea     r14, [rel df2_st_layers]
    add     r14, rax

    %macro UP_ST_F32 2
        mov     edi, r12d
        lea     rsi, [r14 + (%1)*DS_SIZE]
        call    df2_st_upload_f32
        test    rax, rax
        jz      .up_err
        mov     [r15 + (%2)*8], rax
    %endmacro

    %macro UP_ST_QMAT 3
        mov     edi, r12d
        lea     rsi, [r14 + (%1)*DS_SIZE]
        mov     edx, %3
        xor     ecx, ecx
        call    df2_st_pack_upload
        test    rax, rax
        jz      .up_err
        mov     [r15 + (%2)*8], rax
        cmp     dword [rel df2_mode], DF2_MODE_FP8
        jne     %%nosc
        mov     edi, r12d
        lea     rsi, [r14 + (%1)*DS_SIZE]
        mov     edx, %3
        xor     ecx, ecx
        call    df2_st_upload_fp8_scales
        test    rax, rax
        jz      .up_err
        mov     [rbp + (%2)*8], rax
    %%nosc:
    %endmacro

    test    r12d, r12d
    jz      .lay_full_up
    cmp     dword [rel df2_tp1_upload], 0
    je      .lay_full_up
    ; TP=1 half 1: alias replicated F32 norms, conv bases, and DF2_SH_FULL conv_proj from half 0!
    mov     rax, [r15 - (5 * 128) + DF2_G_ATTN_NORM*8]
    mov     [r15 + DF2_G_ATTN_NORM*8], rax
    mov     rax, [r15 - (5 * 128) + DF2_G_FFN_NORM*8]
    mov     [r15 + DF2_G_FFN_NORM*8], rax
    mov     rax, [r15 - (5 * 128) + DF2_G_QNORM*8]
    mov     [r15 + DF2_G_QNORM*8], rax
    mov     rax, [r15 - (5 * 128) + DF2_G_ATTN_CBASE*8]
    mov     [r15 + DF2_G_ATTN_CBASE*8], rax
    mov     rax, [r15 - (5 * 128) + DF2_G_FFN_CBASE*8]
    mov     [r15 + DF2_G_FFN_CBASE*8], rax
    mov     rax, [r15 - (5 * 128) + DF2_G_ATTN_CPROJ*8]
    mov     [r15 + DF2_G_ATTN_CPROJ*8], rax
    mov     rax, [rbp - (5 * 128) + DF2_G_ATTN_CPROJ*8]
    mov     [rbp + DF2_G_ATTN_CPROJ*8], rax
    mov     rax, [r15 - (5 * 128) + DF2_G_FFN_CPROJ*8]
    mov     [r15 + DF2_G_FFN_CPROJ*8], rax
    mov     rax, [rbp - (5 * 128) + DF2_G_FFN_CPROJ*8]
    mov     [rbp + DF2_G_FFN_CPROJ*8], rax
    jmp     .lay_full_done
.lay_full_up:
    UP_ST_F32  DH_SL_ATTN_NORM, DF2_G_ATTN_NORM
    UP_ST_F32  DH_SL_FFN_NORM,  DF2_G_FFN_NORM
    UP_ST_F32  DH_SL_QNORM,     DF2_G_QNORM
    UP_ST_F32  DH_SL_ATTN_CB,   DF2_G_ATTN_CBASE
    UP_ST_F32  DH_SL_FFN_CB,    DF2_G_FFN_CBASE

    UP_ST_QMAT DH_SL_ATTN_CP,   DF2_G_ATTN_CPROJ, DF2_SH_FULL
    UP_ST_QMAT DH_SL_FFN_CP,    DF2_G_FFN_CPROJ,  DF2_SH_FULL
.lay_full_done:

    ; Fused QKV ([3072, 5120] = Q_half(2048) + K_half(512) + V_half(512), SH_ROW_HALF)
    mov     rsi, (96 * 20 * 6400)
    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .qkv_al
    mov     rsi, (96 * 20 * 8192)
.qkv_al:
    mov     edi, r12d
    call    df2_slab_alloc
    test    rax, rax
    jz      .up_err
    mov     [r15 + DF2_G_QKV*8], rax
    mov     rbx, rax

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_Q*DS_SIZE]
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, rbx
    call    df2_st_pack_upload
    test    rax, rax
    jz      .up_err
    add     rbx, rdx

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_K*DS_SIZE]
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, rbx
    call    df2_st_pack_upload
    test    rax, rax
    jz      .up_err
    add     rbx, rdx

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_V*DS_SIZE]
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, rbx
    call    df2_st_pack_upload
    test    rax, rax
    jz      .up_err

    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .qkv_nosc
    mov     rsi, (3072 * 4)
    cmp     dword [rel df2_fp8_scale_is_f16], 0
    je      .qkv_scal
    mov     rsi, (3072 * 2)
.qkv_scal:
    mov     edi, r12d
    call    df2_slab_alloc
    test    rax, rax
    jz      .up_err
    mov     [rbp + DF2_G_QKV*8], rax
    mov     rbx, rax

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_Q*DS_SIZE]
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, rbx
    call    df2_st_upload_fp8_scales
    test    rax, rax
    jz      .up_err
    add     rbx, rdx

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_K*DS_SIZE]
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, rbx
    call    df2_st_upload_fp8_scales
    test    rax, rax
    jz      .up_err
    add     rbx, rdx

    mov     edi, r12d
    lea     rsi, [r14 + DH_SL_V*DS_SIZE]
    mov     edx, DF2_SH_ROW_HALF
    mov     rcx, rbx
    call    df2_st_upload_fp8_scales
    test    rax, rax
    jz      .up_err
.qkv_nosc:

    UP_ST_QMAT DH_SL_O,         DF2_G_O,          DF2_SH_COL_HALF
    UP_ST_QMAT DH_SL_GATE,      DF2_G_GATE,       DF2_SH_ROW_HALF
    UP_ST_QMAT DH_SL_UP,        DF2_G_UP,         DF2_SH_ROW_HALF
    UP_ST_QMAT DH_SL_DOWN,      DF2_G_DOWN,       DF2_SH_COL_HALF

    inc     r13d
    cmp     r13d, 5
    jl      .lay_lp

    ; 5. Selector weights (GPU 0: sel_hid + sel_pred; GPU 1 PEER: sel_succ!)
    test    r12d, r12d
    jnz     .sel_g1

    xor     edi, edi
    lea     rsi, [rel df2_st_glob + DF2_ST_SEL_HID * DS_SIZE]
    mov     edx, DF2_SH_FULL
    xor     ecx, ecx
    call    df2_st_pack_upload
    test    rax, rax
    jz      .up_err
    mov     [rel df2_gpu_sel_hid], rax
    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .sh_nosc
    xor     edi, edi
    lea     rsi, [rel df2_st_glob + DF2_ST_SEL_HID * DS_SIZE]
    mov     edx, DF2_SH_FULL
    xor     ecx, ecx
    call    df2_st_upload_fp8_scales
    test    rax, rax
    jz      .up_err
    mov     [rel df2_gpu_sel_hid_sc], rax
.sh_nosc:

    xor     edi, edi
    lea     rsi, [rel df2_st_glob + DF2_ST_SEL_PRED * DS_SIZE]
    xor     edx, edx
    call    df2_st_upload_codebook
    test    rax, rax
    jz      .up_err
    mov     [rel df2_gpu_sel_pred], rax
    jmp     .rank_next

.sel_g1:
    mov     edi, 1
    mov     esi, GPU_ALLOC_PEER
    cmp     dword [rel df2_tp1_upload], 0
    je      .sel_g1_alloc
    xor     edi, edi
    xor     esi, esi                            ; TP=1: local GPU 0 alloc, zero GPU_ALLOC_PEER!
.sel_g1_alloc:
    push    rsi
    call    gpu_set_active
    pop     rsi
    mov     rdi, DF2_PEER_BYTES
    call    gpu_alloc
    test    rax, rax
    jz      .up_err
    mov     [rel df2_gpu_sel_succ], rax

    mov     edi, 1
    cmp     dword [rel df2_tp1_upload], 0
    je      .sel_g1_cb
    xor     edi, edi
.sel_g1_cb:
    lea     rsi, [rel df2_st_glob + DF2_ST_SEL_SUCC * DS_SIZE]
    mov     rdx, rax
    call    df2_st_upload_codebook
    test    rax, rax
    jz      .up_err

.rank_next:
    inc     r12d
    cmp     r12d, 2
    jl      .rank_lp

    lea     rdi, [rel df2_st_up_ok1]
    cmp     dword [rel df2_tp1_upload], 0
    je      .pu_hdr
    lea     rdi, [rel df2_st_up_tp1]
.pu_hdr:
    call    sys_write_str
    lea     rdi, [rel df2_st_m_vfp6]
    cmp     dword [rel df2_mode], DF2_MODE_FP8
    jne     .pu_m
    lea     rdi, [rel df2_st_m_fp8]
.pu_m:
    call    sys_write_str
    lea     rdi, [rel df2_st_up_ok2]
    call    sys_write_str
    cmp     dword [rel df2_tp1_upload], 0
    je      .pu_tp2_mb
    mov     rdi, [rel df2_slab_off]
    add     rdi, [rel df2_slab_off + 8]
    add     rdi, 67543040
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel df2_msg_end]
    call    sys_write_str
    xor     eax, eax
    jmp     .up_unmap
.pu_tp2_mb:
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
    jmp     .up_unmap

.up_err:
    lea     rdi, [rel df2_msg_up_err]
    call    sys_write_str
    mov     rax, -1
.up_unmap:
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
