; ============================================================================
; safetensors_vfp6.asm - Pure x86-64 NASM Multi-Shard .safetensors Loader
;   Zero libc. Zero libcuda.so. Raw Linux syscalls (openat/fstat/mmap/munmap/close).
;
; Loads Hugging Face sharded (model.safetensors.index.json + N shards) or
; single-file (.safetensors) checkpoints directly into TP=2 Volta V100 HBM2
; slabs via gpu_set_active / gpu_alloc / gpu_dma_copy:
;   - V100-FP6 (E2M3, g=64): triplet (*.lo4 + *.hi2 + *.scales) assembled on
;     the fly into exact 6,400 B QT_VFP6_RD32 tiles, OR pre-packed *.vfp6!
;   - INT8 (g=64, FP16):     pair (*.q8 + *.scales) assembled on the fly into
;     exact 8,448 B QT_I8G64_RD32 tiles, OR pre-packed *.i8g64!
;   - Batched 4 MiB H2D staging (<= 655 VFP6 or 496 I8G64 tiles / DMA call!)
;   - Exact Qwen3.8-27B TP=2 GDN V-head sharding matching gguf_qwen38.asm:
;       SH_ROW_VPERM (groups {0,2,4}/{1,3,5}), SH_COL_VPERM, SH_QKV_VPERM
;       ({0,2,4,6,8}/{1,3,5,7,9}), and SH_CONV_QKV_VPERM_T ([10240,4]->[4,5120])!
;   - Exact TP=2 FR-Spec 64K even/odd 32-row tile striping (SH_FRSPEC_EO) on
;     output.weight + matching perm_to_vocab LUT permutation when present!
;   - Supports blk.<L>.*, model.layers.<L>.*, and model.language_model.layers.<L>.*
;
; Matches gguf_qwen38.asm GSLOT (16B: va, qtype, sb) & SL_* slot conventions.
; ============================================================================

bits 64
default rel

; --- Linux x86-64 raw syscall constants (self-contained, zero libc) ---
%define ST_SYS_close        3
%define ST_SYS_fstat        5
%define ST_SYS_mmap         9
%define ST_SYS_munmap       11
%define ST_SYS_fadvise64    221
%define ST_SYS_openat       257
%define ST_POSIX_FADV_DONTNEED 4
%define ST_AT_FDCWD         -100
%define ST_O_RDONLY         0
%define ST_PROT_READ        1
%define ST_MAP_PRIVATE      2
%define ST_STAT_ST_SIZE     48

; --- GPU alloc flags (matching nvrm.asm / gguf_qwen38.asm) ---
%define ST_GPU_ALLOC_SYSMEM 1
%define ST_GPU_ALLOC_CPU    2
%define ST_GPU_ALLOC_LOW_VA 8
%define ST_GPU_ALLOC_CACHED 32

; --- DIAMOND Quant Type IDs (matching kernels_diamond_vfp6_sm70.asm) ---
%define QT_F32              0
%define QT_F16              1
%define QT_VFP6_RD32        120         ; 6,400 B per [32 x 256] tile (6.250 bpw)
%define QT_I8G64_RD32       121         ; 8,448 B per [32 x 256] tile (8.250 bpw)
%define QT_U32_LUT          122         ; perm_to_vocab u32[vocab_size]

; --- Safetensors dtype enum ---
%define ST_DT_UNKNOWN       0
%define ST_DT_F32           1
%define ST_DT_F16           2
%define ST_DT_BF16          3
%define ST_DT_U8            4
%define ST_DT_I8            5
%define ST_DT_U16           6
%define ST_DT_U32           7

; --- Tensor sub-role (component inside a quantized weight slot) ---
%define ST_ROLE_FULL        0           ; standalone F32/F16/U32/pre-packed .vfp6/.i8g64
%define ST_ROLE_VFP6_LO4    1           ; *.lo4   (4096 B/tile)
%define ST_ROLE_VFP6_HI2    2           ; *.hi2   (2048 B/tile)
%define ST_ROLE_I8_Q8       3           ; *.q8    (8192 B/tile)
%define ST_ROLE_SCALES      4           ; *.scales (256 B/tile)

; --- Layer & global slot indices (matching gguf_qwen38.asm!) ---
%define ST_LAY_GLOBAL       -1
%define SL_ATTN_NORM        0
%define SL_POST_NORM        1
%define SL_FFN_GATE         2
%define SL_FFN_UP           3
%define SL_FFN_DOWN         4
%define SL_GDN_QKV          5
%define SL_GDN_GATE         6
%define SL_GDN_OUT          7
%define SL_GDN_ALPHA        8
%define SL_GDN_BETA         9
%define SL_GDN_CONV         10
%define SL_GDN_A            11
%define SL_GDN_DT           12
%define SL_GDN_NORM         13
%define SL_GDN_QKVZ         14
%define SL_ATT_Q            5
%define SL_ATT_K            6
%define SL_ATT_V            7
%define SL_ATT_O            8
%define SL_ATT_QNORM        9
%define SL_ATT_KNORM        10

%define GL_EMBD             0
%define GL_OUT_NORM         1
%define GL_LMHEAD           2
%define GL_PERM_LUT         3

; --- TP=2 Sharding modes (matching gguf_qwen38.asm + FR-Spec EO!) ---
%define SH_FULL             0
%define SH_ROW_HALF         1
%define SH_COL_HALF         2
%define SH_ROW_VPERM        3           ; 6 V-head groups: {0,2,4} on G0, {1,3,5} on G1
%define SH_COL_VPERM        4           ; 6 V-head col-groups: {0,2,4} on G0, {1,3,5} on G1
%define SH_QKV_VPERM        5           ; 10 blocks of 1024 rows: {0,2,4,6,8} G0, {1,3,5,7,9} G1
%define SH_CONV_QKV_VPERM_T 6           ; [10240, 4] f32 -> [4, 5120] f32 transposed V-head order!
%define SH_FRSPEC_EO        7           ; FR-Spec 64K even/odd 32-row tile striping across TP=2!

; --- Table & slab sizing ---
%define ST_MAX_SHARDS       64
%define ST_SHARD_NAME_MAX   256
%define ST_MAX_TENSORS      4096
%define ST_MAX_HEADER_BYTES 0x10000000  ; 256 MiB header sanity cap
%define ST_STAGE_BYTES      (4 << 20)   ; 4 MiB batched H2D staging buffer
%define ST_SLAB_MAX_BYTES   0xE0000000  ; 3.5 GiB max per HBM2 slab
%define ST_MAX_SLABS        8

; Host tensor record (256 bytes each, power-of-2 stride, zero name truncation!):
;   +0   char name[192]     NUL-terminated tensor name (handles long HF names!)
;   +192 u64  data_ptr      host mmap pointer to raw payload
;   +200 u64  nbytes        payload byte length (end - start)
;   +208 u32  dtype         ST_DT_*
;   +212 u32  ndim          0..4
;   +216 u32  shape[4]      dimensions (16 bytes)
;   +232 s32  layer_id      -1=global, 0..63=layer, -2=unclassified
;   +236 u32  slot_id       SL_* or GL_*
;   +240 u32  role          ST_ROLE_*
;   +244 u32  qtype_hint    QT_* (for pre-packed or inferred)
%define TREC_NAME           0
%define TREC_NAME_MAX       191
%define TREC_DATA           192
%define TREC_NBYTES         200
%define TREC_DTYPE          208
%define TREC_NDIM           212
%define TREC_SHAPE          216
%define TREC_LAYER          232
%define TREC_SLOT           236
%define TREC_ROLE           240
%define TREC_QTYPE          244
%define TREC_FLAGS          248
%define TREC_SIZE           256

%define TFLAG_PLUS1         1
%define TFLAG_NEG_EXP       2
%define TFLAG_HF_VPERM      4

; GPU weight slot (16 bytes, 100% identical to gguf_qwen38.asm GSLOT!)
%define GSLOT_VA            0
%define GSLOT_QTYPE         8
%define GSLOT_SB            12
%define GSLOT_SIZE          16
%define GLAYER_STRIDE       (16 * GSLOT_SIZE)

; External GPU driver hooks (implemented in nvrm.asm, or test stubs offline)
extern gpu_set_active
extern gpu_alloc
extern gpu_dma_copy
extern g_embed_host

; Public API
global st_vfp6_load_dir
global st_vfp6_upload_tp2
global st_vfp6_estimate_vram_tp2
global st_vfp6_close
global st_vfp6_find_tensor
global st_vfp6_tensor_count
global st_vfp6_shard_count
global st_gpu_layers, st_gpu_embd, st_gpu_out_norm, st_gpu_lmhead, st_gpu_perm_lut
global st_tensors
global st_perm_host_ptr
global st_frspec_pre_sharded
global g_vfp6_i8g64_v2
global st_parse_kv_v_center_file

section .rodata
s_idx_file:     db "/model.safetensors.index.json", 0
s_single_file:  db "/model.safetensors", 0
s_qc_file:      db "/quantize_config.json", 0
s_ieo_str:      db "interleaved_even_odd", 0
s_weight_map:   db "weight_map", 0
s_metadata:     db "__metadata__", 0
s_fmt_ver:      db "format_version", 0
s_vfp6_v2:      db "diamond-vfp6-v2", 0
s_k_dtype:      db "dtype", 0
s_k_shape:      db "shape", 0
s_k_offsets:    db "data_offsets", 0
s_k_vcenter:    db "kv_v_center", 0

s_dt_f32:       db "F32", 0
s_dt_f16:       db "F16", 0
s_dt_bf16:      db "BF16", 0
s_dt_u8:        db "U8", 0
s_dt_i8:        db "I8", 0
s_dt_u16:       db "U16", 0
s_dt_u32:       db "U32", 0
s_dt_i32:       db "I32", 0

s_suf_lo4:      db ".lo4", 0
s_suf_hi2:      db ".hi2", 0
s_suf_q8:       db ".q8", 0
s_suf_qweight:  db ".qweight", 0
s_suf_scales:   db ".scales", 0
s_suf_vfp6:     db ".vfp6", 0
s_suf_i8g64:    db ".i8g64", 0

; Prefixes
s_pfx_blk:      db "blk.", 0
s_pfx_hf1:      db "model.layers.", 0
s_pfx_hf2:      db "model.language_model.layers.", 0

; Global names
s_n_embd1:      db "token_embd.weight", 0
s_n_embd2:      db "model.embed_tokens.weight", 0
s_n_embd3:      db "model.language_model.embed_tokens.weight", 0
s_n_embd4:      db "model.embed_tokens", 0
s_n_embd5:      db "model.language_model.embed_tokens", 0
s_n_onorm1:     db "output_norm.weight", 0
s_n_onorm2:     db "model.norm.weight", 0
s_n_onorm3:     db "model.language_model.norm.weight", 0
s_n_lm1:        db "output.weight", 0
s_n_lm2:        db "lm_head.weight", 0
s_n_lm3:        db "lm_head", 0
s_n_perm1:      db "perm_to_vocab", 0
s_n_perm2:      db "frspec.perm_to_vocab", 0
s_n_perm3:      db "fr_spec.perm_to_vocab", 0

; Per-layer suffixes (after "blk.<L>.", "model.layers.<L>.", or "model.language_model.layers.<L>.")
s_l_anorm1:     db "attn_norm.weight", 0
s_l_anorm2:     db "input_layernorm.weight", 0
s_l_pnorm1:     db "post_attention_norm.weight", 0
s_l_pnorm2:     db "post_attention_layernorm.weight", 0
s_l_gate1:      db "ffn_gate.weight", 0
s_l_gate2:      db "mlp.gate_proj.weight", 0
s_l_up1:        db "ffn_up.weight", 0
s_l_up2:        db "mlp.up_proj.weight", 0
s_l_down1:      db "ffn_down.weight", 0
s_l_down2:      db "mlp.down_proj.weight", 0
s_l_gqkv1:      db "attn_qkv.weight", 0
s_l_gqkv2:      db "linear_attn.in_proj_qkv.weight", 0
s_l_ggate1:     db "attn_gate.weight", 0
s_l_ggate2:     db "linear_attn.in_proj_z.weight", 0
s_l_gout1:      db "ssm_out.weight", 0
s_l_gout2:      db "linear_attn.out_proj.weight", 0
s_l_galpha1:    db "ssm_alpha.weight", 0
s_l_galpha2:    db "linear_attn.in_proj_a.weight", 0
s_l_gbeta1:     db "ssm_beta.weight", 0
s_l_gbeta2:     db "linear_attn.in_proj_b.weight", 0
s_l_gconv1:     db "ssm_conv1d.weight", 0
s_l_gconv2:     db "linear_attn.conv1d.weight", 0
s_l_ga1:        db "ssm_a", 0
s_l_ga2:        db "linear_attn.A_log", 0
s_l_gdt1:       db "ssm_dt.bias", 0
s_l_gdt2:       db "linear_attn.dt_bias", 0
s_l_gnorm1:     db "ssm_norm.weight", 0
s_l_gnorm2:     db "linear_attn.norm.weight", 0
s_l_aq1:        db "attn_q.weight", 0
s_l_aq2:        db "self_attn.q_proj.weight", 0
s_l_ak1:        db "attn_k.weight", 0
s_l_ak2:        db "self_attn.k_proj.weight", 0
s_l_av1:        db "attn_v.weight", 0
s_l_av2:        db "self_attn.v_proj.weight", 0
s_l_ao1:        db "attn_output.weight", 0
s_l_ao2:        db "self_attn.o_proj.weight", 0
s_l_aqn1:       db "attn_q_norm.weight", 0
s_l_aqn2:       db "self_attn.q_norm.weight", 0
s_l_akn1:       db "attn_k_norm.weight", 0
s_l_akn2:       db "self_attn.k_norm.weight", 0
s_l_gate3:      db "mlp.gate_proj", 0
s_l_up3:        db "mlp.up_proj", 0
s_l_down3:      db "mlp.down_proj", 0
s_l_gqkvz1:     db "linear_attn.in_proj_qkvz", 0
s_l_gqkvz2:     db "linear_attn.in_proj_qkvz.weight", 0
s_l_gqkv3:      db "linear_attn.in_proj_qkv", 0
s_l_ggate3:     db "linear_attn.in_proj_z", 0
s_l_gout3:      db "linear_attn.out_proj", 0
s_l_galpha3:    db "linear_attn.in_proj_a", 0
s_l_gbeta3:     db "linear_attn.in_proj_b", 0
s_l_aq3:        db "self_attn.q_proj", 0
s_l_ak3:        db "self_attn.k_proj", 0
s_l_av3:        db "self_attn.v_proj", 0
s_l_ao3:        db "self_attn.o_proj", 0

align 16
st_f32_one:     dd 0x3f800000
align 16
st_xor_i8:      dq 0x8080808080808080, 0x8080808080808080
align 16
st_wrow_lut:    db 0,1,2,3, 8,9,10,11, 4,5,6,7, 12,13,14,15
                db 16,17,18,19, 24,25,26,27, 20,21,22,23, 28,29,30,31
align 16
st_hfv_lut:     db 0,3,6,9,12,15,18,21, 1,4,7,10,13,16,19,22, 2,5,8,11,14,17,20,23

section .bss
alignb 64
st_dir_buf:         resb 512
st_path_buf:        resb 1024
st_stat_buf:        resb 160
st_tmp_key:         resb 256
st_tmp_val:         resb 256
st_base_name:       resb 256

st_shard_cnt:       resd 1
st_tensor_cnt:      resd 1
st_shard_names:     resb (ST_MAX_SHARDS * ST_SHARD_NAME_MAX)
st_shard_fd:        resd ST_MAX_SHARDS
st_shard_base:      resq ST_MAX_SHARDS
st_shard_size:      resq ST_MAX_SHARDS

alignb 64
st_tensors:         resb (ST_MAX_TENSORS * TREC_SIZE)   ; 1 MiB

; Logical slot index: maps (layer_id [0..63] or global [64], slot [0..15], role [0..4]) -> tensor idx (-1 if absent)
; Total: 65 * 16 * 5 = 5,200 s32 = 20,800 B
alignb 64
st_slot_map:        resd (65 * 16 * 5)

; GPU weight tables (100% matching gguf_qwen38.asm GSLOT layout!)
alignb 32
st_gpu_embd:        resb (2 * GSLOT_SIZE)
st_gpu_out_norm:    resb (2 * GSLOT_SIZE)
st_gpu_lmhead:      resb (2 * GSLOT_SIZE)
st_gpu_perm_lut:    resb (2 * GSLOT_SIZE)
st_gpu_layers:      resb (2 * 64 * GLAYER_STRIDE)
st_perm_host_ptr:   resq 1
g_vfp6_i8g64_v2:    resd 1
st_embd_host_va:    resq 1
st_frspec_pre_sharded: resd 1

; Per-GPU slab allocator state
st_stage_va:        resq 1
st_slab_va:         resq (2 * ST_MAX_SLABS)
st_slab_sz:         resq ST_MAX_SLABS
st_slab_cnt:        resq 1
st_slab_cur:        resq 2
st_slab_off:        resq 2
st_slab_total:      resq 2
st_sim_cur:         resq 1
st_sim_off:         resq 1

section .text

; ============================================================================
; 1. Raw Linux Syscall & String Helpers (Zero libc!)
; ============================================================================

; int64 _st_open_ro(const char *path [rdi])
_st_open_ro:
    mov     rsi, rdi
    mov     rdi, ST_AT_FDCWD
    mov     edx, ST_O_RDONLY
    xor     r10d, r10d
    mov     eax, ST_SYS_openat
    syscall
    ret

; int64 _st_mmap_file_ro(const char *path [rdi], int32 *out_fd [rsi], uint64 *out_sz [rdx])
; Returns mmap base ptr in rax, or negative on error.
_st_mmap_file_ro:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi                    ; out_fd
    mov     r13, rdx                    ; out_sz

    call    _st_open_ro
    test    rax, rax
    js      .mf_err
    mov     ebx, eax                    ; fd

    mov     edi, ebx
    lea     rsi, [rel st_stat_buf]
    mov     eax, ST_SYS_fstat
    syscall
    test    rax, rax
    js      .mf_close_err

    mov     rsi, [rel st_stat_buf + ST_STAT_ST_SIZE]
    test    rsi, rsi
    jz      .mf_close_err
    mov     [r13], rsi                  ; *out_sz

    xor     edi, edi                    ; addr = NULL
    mov     edx, ST_PROT_READ
    mov     r10d, ST_MAP_PRIVATE
    mov     r8d, ebx                    ; fd
    xor     r9d, r9d
    mov     eax, ST_SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .mf_close_err

    mov     [r12], ebx                  ; *out_fd
    jmp     .mf_ret

.mf_close_err:
    mov     edi, ebx
    mov     eax, ST_SYS_close
    syscall
.mf_err:
    mov     rax, -1
.mf_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; int _st_streq(const char *a [rdi], const char *b [rsi]) -> eax=1 if equal else 0
_st_streq:
.eq_lp:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .eq_no
    test    al, al
    jz      .eq_yes
    inc     rdi
    inc     rsi
    jmp     .eq_lp
.eq_yes:
    mov     eax, 1
    ret
.eq_no:
    xor     eax, eax
    ret

; const char *_st_strip_prefix(const char *s [rdi], const char *pfx [rsi])
; Returns pointer past prefix in rax, or 0 if no match.
_st_strip_prefix:
.sp_lp:
    mov     al, [rsi]
    test    al, al
    jz      .sp_hit
    cmp     al, [rdi]
    jne     .sp_no
    inc     rdi
    inc     rsi
    jmp     .sp_lp
.sp_hit:
    mov     rax, rdi
    ret
.sp_no:
    xor     eax, eax
    ret

; uint64 _st_strlen(const char *s [rdi]) -> rax
_st_strlen:
    xor     eax, eax
.sl_lp:
    cmp     byte [rdi + rax], 0
    je      .sl_done
    inc     rax
    jmp     .sl_lp
.sl_done:
    ret

; int _st_ends_with(const char *s [rdi], const char *suf [rsi]) -> eax=1 if suffix matches
; If match, returns prefix length in rdx!
_st_ends_with:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    call    _st_strlen
    mov     rcx, rax                    ; len_s
    mov     rdi, r12
    call    _st_strlen                  ; len_suf
    cmp     rcx, rax
    jb      .ew_no
    sub     rcx, rax
    mov     rdx, rcx                    ; prefix_len
    lea     rdi, [rbx + rcx]
    mov     rsi, r12
    call    _st_streq
    jmp     .ew_ret
.ew_no:
    xor     eax, eax
.ew_ret:
    pop     r12
    pop     rbx
    ret

; Build path = dir + "/" + rel into dst [rdi] (clamped to 1023 bytes)
; _st_join_path(dst [rdi], dir [rsi], rel [rdx], add_slash [ecx])
_st_join_path:
    push    rbx
    mov     rbx, rdi
    xor     r8d, r8d
.jp_d:
    mov     al, [rsi]
    test    al, al
    jz      .jp_sl
    cmp     r8d, 1020
    jae     .jp_term
    mov     [rbx + r8], al
    inc     rsi
    inc     r8d
    jmp     .jp_d
.jp_sl:
    test    ecx, ecx
    jz      .jp_r
    cmp     r8d, 1020
    jae     .jp_term
    mov     byte [rbx + r8], '/'
    inc     r8d
.jp_r:
    mov     al, [rdx]
    test    al, al
    jz      .jp_term
    cmp     r8d, 1022
    jae     .jp_term
    mov     [rbx + r8], al
    inc     rdx
    inc     r8d
    jmp     .jp_r
.jp_term:
    mov     byte [rbx + r8], 0
    pop     rbx
    ret

; ============================================================================
; 2. Strict Bounds-Checked Minimal JSON Lexer/Parser (Zero libc!)
;    Cursor convention: rbx = cur_ptr, r15 = end_ptr
; ============================================================================

; Advance rbx past JSON whitespace (' ', '\t', '\n', '\r')
_json_ws:
.ws_lp:
    cmp     rbx, r15
    jae     .ws_done
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws_adv
    cmp     al, 9
    je      .ws_adv
    cmp     al, 10
    je      .ws_adv
    cmp     al, 13
    je      .ws_adv
    jmp     .ws_done
.ws_adv:
    inc     rbx
    jmp     .ws_lp
.ws_done:
    ret

; Parse JSON string into dst [rdi], max_cap [esi] (incl. NUL).
; Handles \" and \\ escapes and \uXXXX. Advances rbx past closing '"'. Returns 0 or -1.
_json_str:
    call    _json_ws
    cmp     rbx, r15
    jae     .js_err
    cmp     byte [rbx], '"'
    jne     .js_err
    inc     rbx
    xor     ecx, ecx
    dec     esi                         ; leave room for NUL
.js_lp:
    cmp     rbx, r15
    jae     .js_err
    movzx   eax, byte [rbx]
    inc     rbx
    cmp     al, '"'
    je      .js_ok
    cmp     al, '\'
    jne     .js_put
    cmp     rbx, r15
    jae     .js_err
    movzx   eax, byte [rbx]
    inc     rbx
    cmp     al, 'u'
    jne     .js_put
    lea     rdx, [rbx + 4]
    cmp     rdx, r15
    ja      .js_err
    mov     rbx, rdx
    mov     al, '?'
.js_put:
    cmp     ecx, esi
    jae     .js_lp
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .js_lp
.js_ok:
    mov     byte [rdi + rcx], 0
    xor     eax, eax
    ret
.js_err:
    mov     rax, -1
    ret

; Parse unsigned decimal integer -> rax (and rdx=0 on ok, -1 on err)
_json_u64:
    call    _json_ws
    cmp     rbx, r15
    jae     .ju_err
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .ju_err
    xor     eax, eax
.ju_lp:
    cmp     rbx, r15
    jae     .ju_ok
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .ju_ok
    imul    rax, rax, 10
    add     rax, rcx
    inc     rbx
    jmp     .ju_lp
.ju_ok:
    xor     edx, edx
    ret
.ju_err:
    mov     rdx, -1
    ret

; Recursively skip any valid JSON value (object, array, string, number, bool, null)
; Rejects empty/missing values (e.g., {"a":}) cleanly! Returns 0 on ok, -1 on err.
_json_skip_val:
    call    _json_ws
    cmp     rbx, r15
    jae     .sv_err
    movzx   eax, byte [rbx]
    cmp     al, '"'
    je      .sv_str
    cmp     al, '{'
    je      .sv_obj
    cmp     al, '['
    je      .sv_arr
    ; primitive (number, true, false, null): MUST consume >= 1 non-delimiter char!
    mov     rdx, rbx
.sv_prim:
    cmp     rbx, r15
    jae     .sv_prim_chk
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .sv_prim_chk
    cmp     al, '}'
    je      .sv_prim_chk
    cmp     al, ']'
    je      .sv_prim_chk
    cmp     al, ':'
    je      .sv_prim_chk
    cmp     al, ' '
    jbe     .sv_prim_chk
    inc     rbx
    jmp     .sv_prim
.sv_prim_chk:
    cmp     rbx, rdx
    je      .sv_err                     ; empty value rejected!
    jmp     .sv_ok

.sv_str:
    inc     rbx
.sv_slp:
    cmp     rbx, r15
    jae     .sv_err
    movzx   eax, byte [rbx]
    inc     rbx
    cmp     al, '"'
    je      .sv_ok
    cmp     al, '\'
    jne     .sv_slp
    cmp     rbx, r15
    jae     .sv_err
    inc     rbx
    jmp     .sv_slp

.sv_obj:
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .sv_err
    cmp     byte [rbx], '}'
    je      .sv_close
.sv_olp:
    call    _json_ws
    cmp     rbx, r15
    jae     .sv_err
    cmp     byte [rbx], '"'             ; JSON object keys MUST be strings!
    jne     .sv_err
    call    _json_skip_val
    test    rax, rax
    js      .sv_err
    call    _json_ws
    cmp     rbx, r15
    jae     .sv_err
    cmp     byte [rbx], ':'
    jne     .sv_err
    inc     rbx
    call    _json_skip_val
    test    rax, rax
    js      .sv_err
    call    _json_ws
    cmp     rbx, r15
    jae     .sv_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .sv_onxt
    cmp     al, '}'
    je      .sv_close
    jmp     .sv_err
.sv_onxt:
    inc     rbx
    jmp     .sv_olp

.sv_arr:
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .sv_err
    cmp     byte [rbx], ']'
    je      .sv_close
.sv_alp:
    call    _json_skip_val
    test    rax, rax
    js      .sv_err
    call    _json_ws
    cmp     rbx, r15
    jae     .sv_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .sv_anxt
    cmp     al, ']'
    je      .sv_close
    jmp     .sv_err
.sv_anxt:
    inc     rbx
    jmp     .sv_alp

.sv_close:
    inc     rbx
.sv_ok:
    xor     eax, eax
    ret
.sv_err:
    mov     rax, -1
    ret

; ============================================================================
; 3. Tensor Name Classifier -> (layer_id, slot_id, role, qtype_hint)
;    _st_classify_record(TREC *rec [rdi])
; ============================================================================
_st_classify_record:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi                    ; rec
    mov     dword [rbx + TREC_LAYER], -2 ; unknown
    mov     dword [rbx + TREC_SLOT], 0
    mov     dword [rbx + TREC_ROLE], ST_ROLE_FULL
    mov     dword [rbx + TREC_QTYPE], QT_F32

    ; Strip known quant suffixes (.lo4, .hi2, .q8, .scales, .vfp6, .i8g64)
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_lo4]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_hi2
    mov     dword [rbx + TREC_ROLE], ST_ROLE_VFP6_LO4
    mov     dword [rbx + TREC_QTYPE], QT_VFP6_RD32
    jmp     .cl_strip
.cl_hi2:
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_hi2]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_q8
    mov     dword [rbx + TREC_ROLE], ST_ROLE_VFP6_HI2
    mov     dword [rbx + TREC_QTYPE], QT_VFP6_RD32
    jmp     .cl_strip
.cl_q8:
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_q8]
    call    _st_ends_with
    test    eax, eax
    jnz     .cl_q8_hit
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_qweight]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_sc
.cl_q8_hit:
    mov     dword [rbx + TREC_ROLE], ST_ROLE_I8_Q8
    mov     dword [rbx + TREC_QTYPE], QT_I8G64_RD32
    jmp     .cl_strip
.cl_sc:
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_scales]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_vfp6
    mov     dword [rbx + TREC_ROLE], ST_ROLE_SCALES
    jmp     .cl_strip
.cl_vfp6:
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_vfp6]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_i8g64
    mov     dword [rbx + TREC_ROLE], ST_ROLE_FULL
    mov     dword [rbx + TREC_QTYPE], QT_VFP6_RD32
    jmp     .cl_strip
.cl_i8g64:
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_i8g64]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_nosuf
    mov     dword [rbx + TREC_ROLE], ST_ROLE_FULL
    mov     dword [rbx + TREC_QTYPE], QT_I8G64_RD32
    jmp     .cl_strip

.cl_nosuf:
    mov     eax, [rbx + TREC_DTYPE]
    cmp     eax, ST_DT_F16
    jne     .cl_dt_u32
    mov     dword [rbx + TREC_QTYPE], QT_F16
    jmp     .cl_fullcopy
.cl_dt_u32:
    cmp     eax, ST_DT_U32
    jne     .cl_fullcopy
    mov     dword [rbx + TREC_QTYPE], QT_U32_LUT
.cl_fullcopy:
    lea     rdi, [rbx + TREC_NAME]
    call    _st_strlen
    mov     rdx, rax

.cl_strip:
    cmp     rdx, 255
    jbe     .cl_lenok
    mov     rdx, 255
.cl_lenok:
    cld
    lea     rsi, [rbx + TREC_NAME]
    lea     rdi, [rel st_base_name]
    mov     rcx, rdx
    rep     movsb
    mov     byte [rdi], 0

    ; Check global tensor names first
    %macro CL_GLOB 3
        lea     rdi, [rel st_base_name]
        lea     rsi, [rel %1]
        call    _st_streq
        test    eax, eax
        jnz     %%hit
        jmp     %%next
    %%hit:
        mov     dword [rbx + TREC_LAYER], ST_LAY_GLOBAL
        mov     dword [rbx + TREC_SLOT], %2
        mov     dword [rbx + TREC_FLAGS], %3
        jmp     .cl_done
    %%next:
    %endmacro

    CL_GLOB s_n_embd1,  GL_EMBD,     0
    CL_GLOB s_n_embd2,  GL_EMBD,     0
    CL_GLOB s_n_embd3,  GL_EMBD,     0
    CL_GLOB s_n_embd4,  GL_EMBD,     0
    CL_GLOB s_n_embd5,  GL_EMBD,     0
    CL_GLOB s_n_onorm1, GL_OUT_NORM, 0
    CL_GLOB s_n_onorm2, GL_OUT_NORM, TFLAG_PLUS1
    CL_GLOB s_n_onorm3, GL_OUT_NORM, TFLAG_PLUS1
    CL_GLOB s_n_lm1,    GL_LMHEAD,   0
    CL_GLOB s_n_lm2,    GL_LMHEAD,   0
    CL_GLOB s_n_lm3,    GL_LMHEAD,   0
    CL_GLOB s_n_perm1,  GL_PERM_LUT, 0
    CL_GLOB s_n_perm2,  GL_PERM_LUT, 0
    CL_GLOB s_n_perm3,  GL_PERM_LUT, 0

    ; Check layer prefixes: "blk.", "model.layers.", "model.language_model.layers."
    lea     rdi, [rel st_base_name]
    lea     rsi, [rel s_pfx_blk]
    call    _st_strip_prefix
    test    rax, rax
    jnz     .cl_pfx_ok
    lea     rdi, [rel st_base_name]
    lea     rsi, [rel s_pfx_hf1]
    call    _st_strip_prefix
    test    rax, rax
    jnz     .cl_pfx_ok
    lea     rdi, [rel st_base_name]
    lea     rsi, [rel s_pfx_hf2]
    call    _st_strip_prefix
    test    rax, rax
    jz      .cl_done
.cl_pfx_ok:
    mov     r12, rax

    xor     r13d, r13d                  ; layer_id
    movzx   eax, byte [r12]
    sub     eax, '0'
    cmp     eax, 9
    ja      .cl_done
.cl_dig:
    movzx   eax, byte [r12]
    sub     eax, '0'
    cmp     eax, 9
    ja      .cl_dot
    imul    r13d, r13d, 10
    add     r13d, eax
    inc     r12
    jmp     .cl_dig
.cl_dot:
    cmp     byte [r12], '.'
    jne     .cl_done
    inc     r12                         ; r12 = suffix after layer prefix
    cmp     r13d, 64
    jae     .cl_done

    %macro CL_LAY 3
        mov     rdi, r12
        lea     rsi, [rel %1]
        call    _st_streq
        test    eax, eax
        jnz     %%hit
        jmp     %%next
    %%hit:
        mov     [rbx + TREC_LAYER], r13d
        mov     dword [rbx + TREC_SLOT], %2
        mov     dword [rbx + TREC_FLAGS], %3
        jmp     .cl_done
    %%next:
    %endmacro

    CL_LAY s_l_anorm1,  SL_ATTN_NORM, 0
    CL_LAY s_l_anorm2,  SL_ATTN_NORM, TFLAG_PLUS1
    CL_LAY s_l_pnorm1,  SL_POST_NORM, 0
    CL_LAY s_l_pnorm2,  SL_POST_NORM, TFLAG_PLUS1
    CL_LAY s_l_gate1,   SL_FFN_GATE,  0
    CL_LAY s_l_gate2,   SL_FFN_GATE,  0
    CL_LAY s_l_gate3,   SL_FFN_GATE,  0
    CL_LAY s_l_up1,     SL_FFN_UP,    0
    CL_LAY s_l_up2,     SL_FFN_UP,    0
    CL_LAY s_l_up3,     SL_FFN_UP,    0
    CL_LAY s_l_down1,   SL_FFN_DOWN,  0
    CL_LAY s_l_down2,   SL_FFN_DOWN,  0
    CL_LAY s_l_down3,   SL_FFN_DOWN,  0
    CL_LAY s_l_gqkvz1,  SL_GDN_QKVZ,  TFLAG_HF_VPERM
    CL_LAY s_l_gqkvz2,  SL_GDN_QKVZ,  TFLAG_HF_VPERM
    CL_LAY s_l_gqkv1,   SL_GDN_QKV,   0
    CL_LAY s_l_gqkv2,   SL_GDN_QKV,   TFLAG_HF_VPERM
    CL_LAY s_l_gqkv3,   SL_GDN_QKV,   TFLAG_HF_VPERM
    CL_LAY s_l_ggate1,  SL_GDN_GATE,  0
    CL_LAY s_l_ggate2,  SL_GDN_GATE,  TFLAG_HF_VPERM
    CL_LAY s_l_ggate3,  SL_GDN_GATE,  TFLAG_HF_VPERM
    CL_LAY s_l_gout1,   SL_GDN_OUT,   0
    CL_LAY s_l_gout2,   SL_GDN_OUT,   TFLAG_HF_VPERM
    CL_LAY s_l_gout3,   SL_GDN_OUT,   TFLAG_HF_VPERM
    CL_LAY s_l_galpha1, SL_GDN_ALPHA, 0
    CL_LAY s_l_galpha2, SL_GDN_ALPHA, TFLAG_HF_VPERM
    CL_LAY s_l_galpha3, SL_GDN_ALPHA, TFLAG_HF_VPERM
    CL_LAY s_l_gbeta1,  SL_GDN_BETA,  0
    CL_LAY s_l_gbeta2,  SL_GDN_BETA,  TFLAG_HF_VPERM
    CL_LAY s_l_gbeta3,  SL_GDN_BETA,  TFLAG_HF_VPERM
    CL_LAY s_l_gconv1,  SL_GDN_CONV,  0
    CL_LAY s_l_gconv2,  SL_GDN_CONV,  TFLAG_HF_VPERM
    CL_LAY s_l_ga1,     SL_GDN_A,     0
    CL_LAY s_l_ga2,     SL_GDN_A,     (TFLAG_HF_VPERM | TFLAG_NEG_EXP)
    CL_LAY s_l_gdt1,    SL_GDN_DT,    0
    CL_LAY s_l_gdt2,    SL_GDN_DT,    TFLAG_HF_VPERM
    CL_LAY s_l_gnorm1,  SL_GDN_NORM,  0
    CL_LAY s_l_gnorm2,  SL_GDN_NORM,  0
    CL_LAY s_l_aq1,     SL_ATT_Q,     0
    CL_LAY s_l_aq2,     SL_ATT_Q,     0
    CL_LAY s_l_aq3,     SL_ATT_Q,     0
    CL_LAY s_l_ak1,     SL_ATT_K,     0
    CL_LAY s_l_ak2,     SL_ATT_K,     0
    CL_LAY s_l_ak3,     SL_ATT_K,     0
    CL_LAY s_l_av1,     SL_ATT_V,     0
    CL_LAY s_l_av2,     SL_ATT_V,     0
    CL_LAY s_l_av3,     SL_ATT_V,     0
    CL_LAY s_l_ao1,     SL_ATT_O,     0
    CL_LAY s_l_ao2,     SL_ATT_O,     0
    CL_LAY s_l_ao3,     SL_ATT_O,     0
    CL_LAY s_l_aqn1,    SL_ATT_QNORM, 0
    CL_LAY s_l_aqn2,    SL_ATT_QNORM, TFLAG_PLUS1
    CL_LAY s_l_akn1,    SL_ATT_KNORM, 0
    CL_LAY s_l_akn2,    SL_ATT_KNORM, TFLAG_PLUS1

.cl_done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Register tensor idx [edi] into st_slot_map if classified
_st_register_slot:
    mov     eax, edi
    shl     rax, 8                      ; * 256 (TREC_SIZE)
    lea     rcx, [rel st_tensors]
    add     rcx, rax
    mov     edx, [rcx + TREC_LAYER]
    cmp     edx, -2
    je      .rs_done
    cmp     edx, ST_LAY_GLOBAL
    jne     .rs_lay
    mov     edx, 64
.rs_lay:
    shl     edx, 4
    add     edx, [rcx + TREC_SLOT]
    imul    edx, edx, 5
    add     edx, [rcx + TREC_ROLE]
    lea     r8, [rel st_slot_map]
    mov     [r8 + rdx*4], edi
.rs_done:
    ret

; ============================================================================
; 4. Shard Discovery (index.json OR single file) + .safetensors Header Parser
; ============================================================================

; Add shard filename [rdi] to st_shard_names[] if not already present. Returns 0 or -1.
_st_add_shard_unique:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, [rel st_shard_cnt]
    xor     ebx, ebx
.asu_lp:
    cmp     ebx, r13d
    jae     .asu_new
    mov     rax, rbx
    shl     rax, 8
    lea     rsi, [rel st_shard_names]
    add     rsi, rax
    mov     rdi, r12
    call    _st_streq
    test    eax, eax
    jnz     .asu_ok
    inc     ebx
    jmp     .asu_lp
.asu_new:
    cmp     r13d, ST_MAX_SHARDS
    jae     .asu_err
    mov     rax, r13
    shl     rax, 8
    lea     rdi, [rel st_shard_names]
    add     rdi, rax
    mov     rsi, r12
    xor     ecx, ecx
.asu_cp:
    mov     al, [rsi + rcx]
    mov     [rdi + rcx], al
    test    al, al
    jz      .asu_inc
    inc     ecx
    cmp     ecx, ST_SHARD_NAME_MAX - 1
    jb      .asu_cp
    mov     byte [rdi + rcx], 0
.asu_inc:
    inc     dword [rel st_shard_cnt]
.asu_ok:
    xor     eax, eax
    jmp     .asu_ret
.asu_err:
    mov     rax, -1
.asu_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Parse model.safetensors.index.json mapped at [rdi..rdi+rsi) -> fills st_shard_names[]
_st_parse_index_json:
    push    rbx
    push    r12
    push    r15
    mov     rbx, rdi
    lea     r15, [rdi + rsi]
    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    cmp     byte [rbx], '{'
    jne     .pi_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    cmp     byte [rbx], '}'
    je      .pi_ok

.pi_top_lp:
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .pi_err
    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    cmp     byte [rbx], ':'
    jne     .pi_err
    inc     rbx

    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_weight_map]
    call    _st_streq
    test    eax, eax
    jz      .pi_skip_top

    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    cmp     byte [rbx], '{'
    jne     .pi_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    cmp     byte [rbx], '}'
    je      .pi_wm_end

.pi_wm_lp:
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .pi_err
    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    cmp     byte [rbx], ':'
    jne     .pi_err
    inc     rbx
    lea     rdi, [rel st_tmp_val]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .pi_err
    lea     rdi, [rel st_tmp_val]
    call    _st_add_shard_unique
    test    rax, rax
    js      .pi_err
    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .pi_wm_nxt
    cmp     al, '}'
    je      .pi_wm_end
    jmp     .pi_err
.pi_wm_nxt:
    inc     rbx
    jmp     .pi_wm_lp
.pi_wm_end:
    inc     rbx
    jmp     .pi_top_sep

.pi_skip_top:
    call    _json_skip_val
    test    rax, rax
    js      .pi_err

.pi_top_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .pi_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .pi_top_nxt
    cmp     al, '}'
    je      .pi_ok
    jmp     .pi_err
.pi_top_nxt:
    inc     rbx
    jmp     .pi_top_lp

.pi_ok:
    xor     eax, eax
    jmp     .pi_ret
.pi_err:
    mov     rax, -1
.pi_ret:
    pop     r15
    pop     r12
    pop     rbx
    ret

; Parse ONE mapped .safetensors shard at base [rdi], file_size [rsi].
; Appends tensor records into st_tensors[] and registers slots. Returns 0 or -1.
_st_parse_shard:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp+0]=data_base, [rsp+8]=data_size, [rsp+16]=rec_ptr, [rsp+24]=off_s, [rsp+32]=off_e

    cmp     rsi, 8
    jb      .ps_err
    mov     rax, [rdi]                  ; 8-byte LE header_len
    test    rax, rax
    jz      .ps_err
    cmp     rax, ST_MAX_HEADER_BYTES
    ja      .ps_err                     ; sanity cap (zero 64-bit wraparound!)
    mov     rcx, rsi
    sub     rcx, 8
    cmp     rax, rcx
    ja      .ps_err                     ; truncated header!

    lea     rcx, [rax + 8]
    lea     rdx, [rdi + rcx]            ; data_base
    mov     [rsp + 0], rdx
    mov     rdx, rsi
    sub     rdx, rcx                    ; data_size
    mov     [rsp + 8], rdx

    lea     rbx, [rdi + 8]              ; JSON header start
    lea     r15, [rbx + rax]            ; JSON header end

    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '{'
    jne     .ps_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '}'
    je      .ps_ok

.ps_t_lp:
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .ps_err
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], ':'
    jne     .ps_err
    inc     rbx

    ; Inspect "__metadata__" for opt-in "format_version": "diamond-vfp6-v2"
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_metadata]
    call    _st_streq
    test    eax, eax
    jz      .ps_tensor_obj
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '{'
    jne     .ps_meta_skip
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '}'
    je      .ps_meta_close
.ps_meta_lp:
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .ps_err
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], ':'
    jne     .ps_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_fmt_ver]
    call    _st_streq
    test    eax, eax
    jz      .ps_meta_skip_val
    cmp     byte [rbx], '"'
    jne     .ps_meta_skip_val
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .ps_err
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_vfp6_v2]
    call    _st_streq
    test    eax, eax
    jz      .ps_meta_sep
    mov     dword [rel g_vfp6_i8g64_v2], 1
    jmp     .ps_meta_sep
.ps_meta_skip_val:
    call    _json_skip_val
    test    rax, rax
    js      .ps_err
.ps_meta_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .ps_meta_nxt
    cmp     al, '}'
    je      .ps_meta_close
    jmp     .ps_err
.ps_meta_nxt:
    inc     rbx
    call    _json_ws
    jmp     .ps_meta_lp
.ps_meta_close:
    inc     rbx
    jmp     .ps_t_sep
.ps_meta_skip:
    call    _json_skip_val
    test    rax, rax
    js      .ps_err
    jmp     .ps_t_sep

.ps_tensor_obj:
    mov     r12d, [rel st_tensor_cnt]
    cmp     r12d, ST_MAX_TENSORS
    jae     .ps_err
    mov     rax, r12
    shl     rax, 8                      ; * 256 (TREC_SIZE)
    lea     r13, [rel st_tensors]
    add     r13, rax                    ; rec_ptr
    mov     [rsp + 16], r13

    ; Zero record & copy name (up to 191 bytes)
    cld
    mov     rdi, r13
    xor     eax, eax
    mov     ecx, TREC_SIZE / 8
    rep     stosq
    lea     rsi, [rel st_tmp_key]
    mov     rdi, r13
    xor     ecx, ecx
.ps_cpn:
    mov     al, [rsi + rcx]
    mov     [rdi + rcx], al
    test    al, al
    jz      .ps_cpn_done
    inc     ecx
    cmp     ecx, TREC_NAME_MAX
    jb      .ps_cpn
    mov     byte [rdi + rcx], 0
.ps_cpn_done:

    mov     qword [rsp + 24], -1        ; off_s sentinel
    mov     qword [rsp + 32], -1        ; off_e sentinel

    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '{'
    jne     .ps_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '}'
    je      .ps_tobj_end

.ps_fld_lp:
    lea     rdi, [rel st_tmp_val]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .ps_err
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], ':'
    jne     .ps_err
    inc     rbx

    ; Field 1: "dtype"
    lea     rdi, [rel st_tmp_val]
    lea     rsi, [rel s_k_dtype]
    call    _st_streq
    test    eax, eax
    jz      .ps_chk_shape
    lea     rdi, [rel st_tmp_val]
    mov     esi, 64
    call    _json_str
    test    rax, rax
    js      .ps_err
    mov     r13, [rsp + 16]
    %macro ST_MAP_DT 2
        lea     rdi, [rel st_tmp_val]
        lea     rsi, [rel %1]
        call    _st_streq
        test    eax, eax
        jz      %%no
        mov     dword [r13 + TREC_DTYPE], %2
        jmp     .ps_fld_sep
    %%no:
    %endmacro
    ST_MAP_DT s_dt_f32,  ST_DT_F32
    ST_MAP_DT s_dt_f16,  ST_DT_F16
    ST_MAP_DT s_dt_bf16, ST_DT_BF16
    ST_MAP_DT s_dt_u8,   ST_DT_U8
    ST_MAP_DT s_dt_i8,   ST_DT_I8
    ST_MAP_DT s_dt_u16,  ST_DT_U16
    ST_MAP_DT s_dt_u32,  ST_DT_U32
    ST_MAP_DT s_dt_i32,  ST_DT_U32
    jmp     .ps_fld_sep

.ps_chk_shape:
    ; Field 2: "shape"
    lea     rdi, [rel st_tmp_val]
    lea     rsi, [rel s_k_shape]
    call    _st_streq
    test    eax, eax
    jz      .ps_chk_offs
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '['
    jne     .ps_err
    inc     rbx
    mov     r13, [rsp + 16]
    xor     r14d, r14d                  ; ndim = 0
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], ']'
    je      .ps_sh_end
.ps_sh_lp:
    call    _json_u64
    test    rdx, rdx
    js      .ps_err
    cmp     r14d, 4
    jae     .ps_sh_skip
    mov     [r13 + TREC_SHAPE + r14*4], eax
    inc     r14d
.ps_sh_skip:
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .ps_sh_nxt
    cmp     al, ']'
    je      .ps_sh_end
    jmp     .ps_err
.ps_sh_nxt:
    inc     rbx
    jmp     .ps_sh_lp
.ps_sh_end:
    inc     rbx
    mov     [r13 + TREC_NDIM], r14d
    jmp     .ps_fld_sep

.ps_chk_offs:
    ; Field 3: "data_offsets": [start, end]
    lea     rdi, [rel st_tmp_val]
    lea     rsi, [rel s_k_offsets]
    call    _st_streq
    test    eax, eax
    jz      .ps_fld_skip
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], '['
    jne     .ps_err
    inc     rbx
    call    _json_u64
    test    rdx, rdx
    js      .ps_err
    mov     [rsp + 24], rax             ; off_s
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], ','
    jne     .ps_err
    inc     rbx
    call    _json_u64
    test    rdx, rdx
    js      .ps_err
    mov     [rsp + 32], rax             ; off_e
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    cmp     byte [rbx], ']'
    jne     .ps_err
    inc     rbx
    jmp     .ps_fld_sep

.ps_fld_skip:
    call    _json_skip_val
    test    rax, rax
    js      .ps_err

.ps_fld_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .ps_fld_nxt
    cmp     al, '}'
    je      .ps_tobj_end
    jmp     .ps_err
.ps_fld_nxt:
    inc     rbx
    jmp     .ps_fld_lp

.ps_tobj_end:
    inc     rbx
    mov     rax, [rsp + 24]
    mov     rcx, [rsp + 32]
    cmp     rax, -1
    je      .ps_err
    cmp     rcx, -1
    je      .ps_err
    cmp     rax, rcx
    ja      .ps_err
    cmp     rcx, [rsp + 8]
    ja      .ps_err

    mov     r13, [rsp + 16]
    mov     rdx, [rsp + 0]
    add     rdx, rax                    ; host data_ptr
    sub     rcx, rax                    ; nbytes
    mov     [r13 + TREC_DATA], rdx
    mov     [r13 + TREC_NBYTES], rcx

    mov     rdi, r13
    call    _st_classify_record
    mov     edi, r12d
    call    _st_register_slot
    inc     dword [rel st_tensor_cnt]

.ps_t_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .ps_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .ps_t_nxt
    cmp     al, '}'
    je      .ps_ok
    jmp     .ps_err
.ps_t_nxt:
    inc     rbx
    jmp     .ps_t_lp

.ps_ok:
    xor     eax, eax
    jmp     .ps_ret
.ps_err:
    mov     rax, -1
.ps_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; PUBLIC: int64 st_vfp6_load_dir(const char *dir_or_file [rdi])
; Opens & parses sharded index.json + all shards (or single .safetensors file).
; Auto-closes any previously opened shards (zero FD/mmap leaks). Returns 0 or -1.
; ============================================================================
st_vfp6_load_dir:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 32                     ; [rsp+0]=tmp_fd, [rsp+8]=tmp_sz, [rsp+16]=tmp_base
    mov     r12, rdi                    ; save dir_or_file path!

    ; Close any previously opened shards cleanly (prevents FD/mmap leaks!)
    call    st_vfp6_close

    mov     dword [rel st_shard_cnt], 0
    mov     dword [rel st_tensor_cnt], 0
    mov     dword [rel st_frspec_pre_sharded], 0
    mov     qword [rel st_perm_host_ptr], 0
    mov     dword [rel g_vfp6_i8g64_v2], 0
    cld
    lea     rdi, [rel st_slot_map]
    mov     eax, -1
    mov     ecx, (65 * 16 * 5)
    rep     stosd

    ; Copy dir_or_file into st_dir_buf (strip trailing '/' if len > 1)
    lea     rdi, [rel st_dir_buf]
    mov     rsi, r12
    xor     ecx, ecx
.ld_cpdir:
    mov     al, [rsi + rcx]
    mov     [rdi + rcx], al
    test    al, al
    jz      .ld_trim
    inc     ecx
    cmp     ecx, 510
    jb      .ld_cpdir
    mov     byte [rdi + rcx], 0
.ld_trim:
    cmp     ecx, 1
    jbe     .ld_try_idx
    cmp     byte [rdi + rcx - 1], '/'
    jne     .ld_try_idx
    dec     ecx
    mov     byte [rdi + rcx], 0

.ld_try_idx:
    ; 1. Try <dir>/model.safetensors.index.json
    lea     rdi, [rel st_path_buf]
    lea     rsi, [rel st_dir_buf]
    lea     rdx, [rel s_idx_file]
    xor     ecx, ecx
    call    _st_join_path

    lea     rdi, [rel st_path_buf]
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _st_mmap_file_ro
    test    rax, rax
    js      .ld_try_single

    mov     [rsp + 16], rax
    mov     rdi, rax
    mov     rsi, [rsp + 8]
    call    _st_parse_index_json
    mov     r13, rax

    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 8]
    mov     eax, ST_SYS_munmap
    syscall
    mov     edi, [rsp + 0]
    mov     eax, ST_SYS_close
    syscall

    test    r13, r13
    js      .ld_fail
    cmp     dword [rel st_shard_cnt], 0
    je      .ld_fail
    jmp     .ld_open_shards

.ld_try_single:
    ; 2. Fallback: <dir>/model.safetensors OR <dir_or_file> directly
    lea     rdi, [rel st_path_buf]
    lea     rsi, [rel st_dir_buf]
    lea     rdx, [rel s_single_file]
    xor     ecx, ecx
    call    _st_join_path
    lea     rdi, [rel st_path_buf]
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _st_mmap_file_ro
    test    rax, rax
    jns     .ld_single_ok

    lea     rdi, [rel st_dir_buf]
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _st_mmap_file_ro
    test    rax, rax
    js      .ld_fail

.ld_single_ok:
    mov     [rel st_shard_base + 0], rax
    mov     rcx, [rsp + 8]
    mov     [rel st_shard_size + 0], rcx
    mov     edx, [rsp + 0]
    mov     [rel st_shard_fd + 0], edx
    mov     dword [rel st_shard_cnt], 1
    mov     rdi, rax
    mov     rsi, rcx
    call    _st_parse_shard
    test    rax, rax
    js      .ld_fail_close
    jmp     .ld_post_parse

.ld_open_shards:
    xor     r13d, r13d
    mov     r14d, [rel st_shard_cnt]
    xor     ecx, ecx
.ld_z_lp:
    cmp     ecx, r14d
    jae     .ld_sh_lp
    lea     r8, [rel st_shard_base]
    mov     qword [r8 + rcx*8], 0
    lea     r8, [rel st_shard_size]
    mov     qword [r8 + rcx*8], 0
    lea     r8, [rel st_shard_fd]
    mov     dword [r8 + rcx*4], -1
    inc     ecx
    jmp     .ld_z_lp

.ld_sh_lp:
    cmp     r13d, r14d
    jae     .ld_ok
    mov     rax, r13
    shl     rax, 8
    lea     rdx, [rel st_shard_names]
    add     rdx, rax
    lea     rdi, [rel st_path_buf]
    lea     rsi, [rel st_dir_buf]
    mov     ecx, 1
    call    _st_join_path

    lea     rdi, [rel st_path_buf]
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _st_mmap_file_ro
    test    rax, rax
    js      .ld_fail_close

    lea     r8, [rel st_shard_base]
    mov     [r8 + r13*8], rax
    mov     rcx, [rsp + 8]
    lea     r8, [rel st_shard_size]
    mov     [r8 + r13*8], rcx
    mov     edx, [rsp + 0]
    lea     r8, [rel st_shard_fd]
    mov     [r8 + r13*4], edx

    mov     rdi, rax
    mov     rsi, rcx
    call    _st_parse_shard
    test    rax, rax
    js      .ld_fail_close

    inc     r13d
    jmp     .ld_sh_lp

.ld_ok:
.ld_post_parse:
    ; Check <dir>/quantize_config.json for "interleaved_even_odd" FR-Spec pre-sharding!
    lea     rdi, [rel st_path_buf]
    lea     rsi, [rel st_dir_buf]
    lea     rdx, [rel s_qc_file]
    xor     ecx, ecx
    call    _st_join_path
    lea     rdi, [rel st_path_buf]
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _st_mmap_file_ro
    test    rax, rax
    js      .ld_no_qc
    mov     [rsp + 16], rax
    mov     rcx, [rsp + 8]
    cmp     rcx, 20
    jb      .ld_qc_unmap
    sub     rcx, 20
    xor     rdx, rdx
.ld_qc_scan:
    cmp     rdx, rcx
    ja      .ld_qc_unmap
    cmp     byte [rax + rdx], 'i'
    jne     .ld_qc_nxt
    push    rcx
    push    rdx
    lea     rsi, [rax + rdx]
    lea     rdi, [rel s_ieo_str]
    mov     ecx, 20
    cld
    repe    cmpsb
    pop     rdx
    pop     rcx
    jne     .ld_qc_nxt
    mov     dword [rel st_frspec_pre_sharded], 1
    jmp     .ld_qc_unmap
.ld_qc_nxt:
    inc     rdx
    jmp     .ld_qc_scan
.ld_qc_unmap:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 8]
    mov     eax, ST_SYS_munmap
    syscall
    mov     edi, [rsp + 0]
    mov     eax, ST_SYS_close
    syscall
.ld_no_qc:
    ; Expand fused SL_GDN_QKVZ (slot 14) -> SL_GDN_QKV (slot 5) + SL_GDN_GATE (slot 6)
    xor     r13d, r13d
.ld_qkvz_lp:
    cmp     r13d, 64
    jae     .ld_qkvz_done
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .ld_qkvz_nxt
    mov     eax, r13d
    shl     eax, 4
    lea     rcx, [rax + SL_GDN_QKVZ]
    imul    ecx, ecx, 5
    lea     r8, [rel st_slot_map]
    lea     r9, [r8 + rcx*4]
    cmp     dword [r9 + ST_ROLE_VFP6_LO4 * 4], 0
    jge     .ld_qkvz_has
    cmp     dword [r9 + ST_ROLE_I8_Q8 * 4], 0
    jl      .ld_qkvz_nxt
.ld_qkvz_has:
    lea     rcx, [rax + SL_GDN_QKV]
    imul    ecx, ecx, 5
    lea     r10, [r8 + rcx*4]
    cmp     dword [r10 + ST_ROLE_VFP6_LO4 * 4], 0
    jge     .ld_qkvz_clr
    cmp     dword [r10 + ST_ROLE_I8_Q8 * 4], 0
    jge     .ld_qkvz_clr
    lea     rcx, [rax + SL_GDN_GATE]
    imul    ecx, ecx, 5
    lea     r11, [r8 + rcx*4]
    cmp     dword [r11 + ST_ROLE_VFP6_LO4 * 4], 0
    jge     .ld_qkvz_clr
    cmp     dword [r11 + ST_ROLE_I8_Q8 * 4], 0
    jge     .ld_qkvz_clr
    xor     edx, edx
.ld_qkvz_cp:
    mov     esi, [r9 + rdx*4]
    mov     [r10 + rdx*4], esi
    mov     [r11 + rdx*4], esi
    inc     edx
    cmp     edx, 5
    jb      .ld_qkvz_cp
.ld_qkvz_clr:
    xor     edx, edx
.ld_qkvz_cl:
    mov     dword [r9 + rdx*4], -1
    inc     edx
    cmp     edx, 5
    jb      .ld_qkvz_cl
.ld_qkvz_nxt:
    inc     r13d
    jmp     .ld_qkvz_lp
.ld_qkvz_done:
    ; Populate st_perm_host_ptr if GL_PERM_LUT is present
    lea     rcx, [rel st_slot_map]
    mov     eax, [rcx + ((64 * 16 + GL_PERM_LUT) * 5 + ST_ROLE_FULL) * 4]
    test    eax, eax
    js      .ld_ok_ret
    movsxd  rdx, eax
    shl     rdx, 8
    lea     rsi, [rel st_tensors]
    mov     rdx, [rsi + rdx + TREC_DATA]
    mov     [rel st_perm_host_ptr], rdx
.ld_ok_ret:
    xor     eax, eax
    jmp     .ld_ret

.ld_fail_close:
    call    st_vfp6_close
.ld_fail:
    mov     rax, -1
.ld_ret:
    add     rsp, 32
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; PUBLIC: void st_vfp6_close(void)
; Unmaps & closes all open shard mmaps cleanly.
; ============================================================================
st_vfp6_close:
    push    rbx
    push    r12
    xor     ebx, ebx
    mov     r12d, [rel st_shard_cnt]
.sc_lp:
    cmp     ebx, r12d
    jae     .sc_done
    lea     r8, [rel st_shard_base]
    mov     rdi, [r8 + rbx*8]
    test    rdi, rdi
    jz      .sc_fd
    lea     r9, [rel st_shard_size]
    mov     rsi, [r9 + rbx*8]
    mov     eax, ST_SYS_munmap
    syscall
    lea     r8, [rel st_shard_base]
    mov     qword [r8 + rbx*8], 0
    lea     r9, [rel st_shard_size]
    mov     qword [r9 + rbx*8], 0
.sc_fd:
    lea     r8, [rel st_shard_fd]
    mov     edi, [r8 + rbx*4]
    cmp     edi, 0
    jl      .sc_nxt
    ; Best-effort Linux page-cache eviction after munmap (self-contained raw syscall
    ; matching ST_SYS_* above so standalone loader harnesses link without syscalls.o).
    xor     esi, esi
    xor     edx, edx
    mov     r10d, ST_POSIX_FADV_DONTNEED
    mov     eax, ST_SYS_fadvise64
    syscall
    lea     r8, [rel st_shard_fd]
    mov     edi, [r8 + rbx*4]
    mov     eax, ST_SYS_close
    syscall
    lea     r8, [rel st_shard_fd]
    mov     dword [r8 + rbx*4], -1
.sc_nxt:
    inc     ebx
    jmp     .sc_lp
.sc_done:
    mov     dword [rel st_shard_cnt], 0
    mov     qword [rel st_perm_host_ptr], 0
    pop     r12
    pop     rbx
    ret

; ============================================================================
; PUBLIC: int32 st_vfp6_tensor_count(void) / st_vfp6_shard_count(void)
; PUBLIC: void *st_vfp6_find_tensor(const char *name [rdi]) -> TREC* or NULL
; ============================================================================
st_vfp6_tensor_count:
    mov     eax, [rel st_tensor_cnt]
    ret

st_vfp6_shard_count:
    mov     eax, [rel st_shard_cnt]
    ret

st_vfp6_find_tensor:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    xor     ebx, ebx
    mov     r13d, [rel st_tensor_cnt]
.ft_lp:
    cmp     ebx, r13d
    jae     .ft_none
    mov     rax, rbx
    shl     rax, 8                      ; * 256 (TREC_SIZE)
    lea     rsi, [rel st_tensors]
    add     rsi, rax
    mov     rdi, r12
    call    _st_streq
    test    eax, eax
    jnz     .ft_hit
    inc     ebx
    jmp     .ft_lp
.ft_hit:
    mov     rax, rbx
    shl     rax, 8
    lea     rcx, [rel st_tensors]
    add     rax, rcx
    jmp     .ft_ret
.ft_none:
    xor     eax, eax
.ft_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 5. TP=2 HBM2 Slab Pre-Sizer & Batched RD32 / V-Head / FR-Spec Uploader
; ============================================================================

; Internal: get TP=2 shard_mode for (lay [edi], slot [esi])
; Exact match to gguf_qwen38.asm GDN V-head sharding + FR-Spec EO when perm_to_vocab exists!
_st_slot_shard_mode:
    cmp     edi, 64                     ; global?
    jne     .sm_lay
    cmp     esi, GL_LMHEAD
    jne     .sm_full
    cmp     dword [rel st_frspec_pre_sharded], 0
    jne     .sm_row
    lea     rcx, [rel st_slot_map]
    mov     eax, [rcx + ((64 * 16 + GL_PERM_LUT) * 5 + ST_ROLE_FULL) * 4]
    cmp     eax, 0
    jl      .sm_row
    mov     eax, SH_FRSPEC_EO
    ret
.sm_lay:
    cmp     esi, SL_ATTN_NORM
    je      .sm_full
    cmp     esi, SL_POST_NORM
    je      .sm_full
    cmp     esi, SL_FFN_DOWN
    je      .sm_col
    ; GDN (lay % 4 != 3) vs Full Attn (lay % 4 == 3)
    mov     eax, edi
    and     eax, 3
    cmp     eax, 3
    je      .sm_att
    cmp     esi, SL_GDN_QKV
    je      .sm_qkv_vp
    cmp     esi, SL_GDN_GATE
    je      .sm_row_vp
    cmp     esi, SL_GDN_OUT
    je      .sm_col_vp
    cmp     esi, SL_GDN_ALPHA
    je      .sm_row_vp
    cmp     esi, SL_GDN_BETA
    je      .sm_row_vp
    cmp     esi, SL_GDN_CONV
    je      .sm_conv_t
    cmp     esi, SL_GDN_A
    je      .sm_row_vp
    cmp     esi, SL_GDN_DT
    je      .sm_row_vp
    cmp     esi, SL_GDN_NORM
    je      .sm_full
    jmp     .sm_row
.sm_att:
    cmp     esi, SL_ATT_O
    je      .sm_col
    cmp     esi, SL_ATT_QNORM
    je      .sm_full
    cmp     esi, SL_ATT_KNORM
    je      .sm_full
.sm_row:
    mov     eax, SH_ROW_HALF
    ret
.sm_col:
    mov     eax, SH_COL_HALF
    ret
.sm_row_vp:
    mov     eax, SH_ROW_VPERM
    ret
.sm_col_vp:
    mov     eax, SH_COL_VPERM
    ret
.sm_qkv_vp:
    mov     eax, SH_QKV_VPERM
    ret
.sm_conv_t:
    mov     eax, SH_CONV_QKV_VPERM_T
    ret
.sm_full:
    mov     eax, SH_FULL
    ret

; Internal: distinguish HF 2D row-major [M, K/8 | K] + scales [M, K/64] from 2D/3D pre-tiled tensors!
; Args: rdi = weight TREC*, rsi = scales TREC*, edx = is_i8 (0=VFP6, 1=INT8) -> eax (1=HF 2D, 0=pre-tiled)
_st_is_hf_2d:
    cmp     dword [rdi + TREC_NDIM], 2
    jne     .ih2_no
    cmp     dword [rsi + TREC_NDIM], 2
    jne     .ih2_no
    mov     eax, [rdi + TREC_SHAPE + 0]
    cmp     eax, [rsi + TREC_SHAPE + 0]
    jne     .ih2_no
    cmp     eax, 32
    jb      .ih2_no
    test    eax, 31
    jnz     .ih2_no
    mov     ecx, [rsi + TREC_SHAPE + 4]
    test    ecx, ecx
    jz      .ih2_no
    test    ecx, 3
    jnz     .ih2_no
    mov     r8d, [rdi + TREC_SHAPE + 4]
    test    edx, edx
    jnz     .ih2_i8
    cmp     dword [rdi + TREC_DTYPE], ST_DT_U32
    jne     .ih2_no
    lea     eax, [ecx * 8]
    cmp     r8d, eax
    jne     .ih2_no
    cmp     r8d, 1024
    jne     .ih2_yes
    cmp     ecx, 128
    je      .ih2_no
    jmp     .ih2_yes
.ih2_i8:
    mov     eax, ecx
    shl     eax, 6
    cmp     r8d, eax
    jne     .ih2_no
    cmp     dword [rdi + TREC_DTYPE], ST_DT_I8
    je      .ih2_yes
    cmp     r8d, 8192
    jne     .ih2_yes
    cmp     ecx, 128
    je      .ih2_no
.ih2_yes:
    mov     eax, 1
    ret
.ih2_no:
    xor     eax, eax
    ret

; Internal: compute local uploaded byte size, qtype, kind, and GSLOT_SB for (lay [edi], slot [esi], n_ranks [edx])
; Returns: rax = local_bytes (0 if absent), ecx = qtype, r8d = kind (0=none,1=vfp6_tri,2=i8_pair,3=full), r9d = local_sb
_st_slot_info:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi                   ; lay (0..64)
    mov     r13d, edx                   ; n_ranks (1 or 2)

    mov     eax, edi
    shl     eax, 4
    add     eax, esi
    imul    eax, eax, 5
    lea     rbx, [rel st_slot_map]
    lea     rbx, [rbx + rax*4]

    ; Kind 1: V100-FP6 triplet (LO4 + HI2 + SCALES)
    mov     r9d, [rbx + ST_ROLE_VFP6_LO4 * 4]
    mov     r10d, [rbx + ST_ROLE_VFP6_HI2 * 4]
    mov     r11d, [rbx + ST_ROLE_SCALES * 4]
    cmp     r9d, 0
    jl      .si_chk_i8
    cmp     r10d, 0
    jl      .si_chk_i8
    cmp     r11d, 0
    jl      .si_chk_i8
    mov     rax, r9
    shl     rax, 8
    lea     rcx, [rel st_tensors]
    lea     r10, [rcx + rax]
    mov     rax, r11
    shl     rax, 8
    lea     r11, [rcx + rax]
    push    rsi
    mov     rdi, r10
    mov     rsi, r11
    xor     edx, edx
    call    _st_is_hf_2d
    pop     rsi
    test    eax, eax
    jz      .si_vfp6_pretiled
    mov     eax, [r10 + TREC_SHAPE + 0]
    cmp     eax, 16384
    jne     .si_vfp6_2d_m
    cmp     r12d, 64
    jae     .si_vfp6_2d_m
    cmp     esi, SL_GDN_QKV
    jne     .si_vfp6_2d_chkz
    mov     eax, 10240
    jmp     .si_vfp6_2d_m
.si_vfp6_2d_chkz:
    cmp     esi, SL_GDN_GATE
    jne     .si_vfp6_2d_m
    mov     eax, 6144
.si_vfp6_2d_m:
    shr     eax, 5
    mov     edx, [r10 + TREC_SHAPE + 4]
    shr     edx, 5
    imul    rax, rdx
    jmp     .si_vfp6_fin
.si_vfp6_pretiled:
    mov     rax, [r10 + TREC_NBYTES]
    shr     rax, 12
.si_vfp6_fin:
    mov     r9, rax
    shl     r9, 5
    imul    rax, rax, 6400
    mov     ecx, QT_VFP6_RD32
    mov     r8d, 1
    jmp     .si_apply_tp

.si_chk_i8:
    mov     r9d, [rbx + ST_ROLE_I8_Q8 * 4]
    cmp     r9d, 0
    jl      .si_chk_full
    cmp     r11d, 0
    jl      .si_chk_full
    mov     rax, r9
    shl     rax, 8
    lea     rcx, [rel st_tensors]
    lea     r10, [rcx + rax]
    mov     rax, r11
    shl     rax, 8
    lea     r11, [rcx + rax]
    push    rsi
    mov     rdi, r10
    mov     rsi, r11
    mov     edx, 1
    call    _st_is_hf_2d
    pop     rsi
    test    eax, eax
    jz      .si_i8_pretiled
    mov     eax, [r10 + TREC_SHAPE + 0]
    cmp     eax, 16384
    jne     .si_i8_2d_m
    cmp     r12d, 64
    jae     .si_i8_2d_m
    cmp     esi, SL_GDN_QKV
    jne     .si_i8_2d_chkz
    mov     eax, 10240
    jmp     .si_i8_2d_m
.si_i8_2d_chkz:
    cmp     esi, SL_GDN_GATE
    jne     .si_i8_2d_m
    mov     eax, 6144
.si_i8_2d_m:
    shr     eax, 5
    mov     edx, [r10 + TREC_SHAPE + 4]
    shr     edx, 8
    imul    rax, rdx
    jmp     .si_i8_fin
.si_i8_pretiled:
    mov     rax, [r10 + TREC_NBYTES]
    shr     rax, 13
.si_i8_fin:
    mov     r9, rax
    shl     r9, 5
    imul    rax, rax, 8448
    mov     ecx, QT_I8G64_RD32
    mov     r8d, 2
    jmp     .si_apply_tp

.si_chk_full:
    mov     r9d, [rbx + ST_ROLE_FULL * 4]
    cmp     r9d, 0
    jl      .si_absent
    mov     rax, r9
    shl     rax, 8
    lea     rcx, [rel st_tensors]
    lea     r10, [rcx + rax]
    mov     edx, [r10 + TREC_QTYPE]
    mov     rax, [r10 + TREC_NBYTES]
    mov     ecx, edx
    mov     r8d, 3
    cmp     r12d, 64
    jae     .si_full_norm
    mov     r11d, r12d
    and     r11d, 3
    cmp     r11d, 3
    je      .si_full_norm
    cmp     esi, SL_GDN_CONV
    jne     .si_full_norm
    cmp     dword [r10 + TREC_DTYPE], ST_DT_F16
    jne     .si_full_norm
    shl     rax, 1
    mov     ecx, QT_F32
.si_full_norm:
    ; Compute GSLOT_SB cleanly without u32 overflow!
    cmp     ecx, QT_VFP6_RD32
    je      .si_full_vfp6_sb
    cmp     ecx, QT_I8G64_RD32
    je      .si_full_i8_sb
    cmp     ecx, QT_F16
    je      .si_full_f16_sb
    mov     r9, rax
    shr     r9, 2                       ; F32 / U32 element count
    jmp     .si_apply_tp
.si_full_f16_sb:
    mov     r9, rax
    shr     r9, 1                       ; F16 element count
    jmp     .si_apply_tp
.si_full_vfp6_sb:
    push    rax
    xor     edx, edx
    mov     r10d, 6400
    div     r10
    shl     rax, 5                      ; tiles * 32
    mov     r9, rax
    pop     rax
    jmp     .si_apply_tp
.si_full_i8_sb:
    push    rax
    xor     edx, edx
    mov     r10d, 8448
    div     r10
    shl     rax, 5                      ; tiles * 32
    mov     r9, rax
    pop     rax

.si_apply_tp:
    cmp     r13d, 2
    jne     .si_ret
    push    rax
    push    rcx
    push    r8
    push    r9
    mov     edi, r12d
    call    _st_slot_shard_mode
    mov     edx, eax
    pop     r9
    pop     r8
    pop     rcx
    pop     rax
    cmp     edx, SH_FULL
    je      .si_ret
    shr     rax, 1                      ; TP=2 half bytes per GPU!
    shr     r9, 1                       ; TP=2 half superblocks/elems per GPU!
    jmp     .si_ret

.si_absent:
    xor     eax, eax
    xor     ecx, ecx
    xor     r8d, r8d
    xor     r9d, r9d
.si_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: dry-run slab pre-sum add (rdi = nbytes) -> rax = 0 or -1
_st_presum_add:
    lea     rcx, [rdi + 255]
    and     rcx, -256
    mov     rax, [rel st_sim_cur]
    mov     rdx, [rel st_sim_off]
    lea     r8, [rdx + rcx]
    mov     r9d, ST_SLAB_MAX_BYTES
    cmp     r8, r9
    jbe     .psa_fit
    lea     r10, [rel st_slab_sz]
    mov     [r10 + rax*8], rdx
    inc     rax
    cmp     rax, ST_MAX_SLABS
    jae     .psa_err
    mov     [rel st_sim_cur], rax
    xor     edx, edx
    lea     r8, [rcx]
.psa_fit:
    mov     [rel st_sim_off], r8
    xor     eax, eax
    ret
.psa_err:
    mov     rax, -1
    ret

; Internal: bump-allocate nbytes [rsi] from rank [edi]'s HBM2 slabs -> rax = gpu_va (or 0)
_st_slab_alloc:
    lea     rcx, [rsi + 255]
    and     rcx, -256
    mov     eax, edi
    lea     r10, [rel st_slab_off]
    lea     r11, [rel st_slab_cur]
    mov     rdx, [r10 + rax*8]
    lea     r8, [rdx + rcx]
    mov     r9d, ST_SLAB_MAX_BYTES
    cmp     r8, r9
    jbe     .sa_ok
    inc     qword [r11 + rax*8]
    mov     qword [r10 + rax*8], 0
    xor     edx, edx
    mov     r8, rcx
.sa_ok:
    mov     r9, [r11 + rax*8]
    cmp     r9, [rel st_slab_cnt]
    jae     .sa_fail
    mov     [r10 + rax*8], r8
    lea     r10, [rel st_slab_total]
    add     [r10 + rax*8], rcx
    shl     rax, 3
    add     rax, r9
    lea     r10, [rel st_slab_va]
    mov     rax, [r10 + rax*8]
    add     rax, rdx
    ret
.sa_fail:
    xor     eax, eax
    ret

; Internal: ensure [rdi] contiguous bytes fit in current dry-run slab (for ALPHA+BETA contiguity!)
_st_presum_ensure_room:
    lea     rcx, [rdi + 255]
    and     rcx, -256
    mov     rax, [rel st_sim_cur]
    mov     rdx, [rel st_sim_off]
    lea     r8, [rdx + rcx]
    mov     r9d, ST_SLAB_MAX_BYTES
    cmp     r8, r9
    jbe     .per_ok
    lea     r10, [rel st_slab_sz]
    mov     [r10 + rax*8], rdx
    inc     rax
    cmp     rax, ST_MAX_SLABS
    jae     .per_err
    mov     [rel st_sim_cur], rax
    mov     qword [rel st_sim_off], 0
.per_ok:
    xor     eax, eax
    ret
.per_err:
    mov     rax, -1
    ret

; Internal: ensure [rsi] contiguous bytes fit in current rank [edi] slab
_st_slab_ensure_room:
    lea     rcx, [rsi + 255]
    and     rcx, -256
    mov     eax, edi
    lea     r10, [rel st_slab_off]
    lea     r11, [rel st_slab_cur]
    mov     rdx, [r10 + rax*8]
    lea     r8, [rdx + rcx]
    mov     r9d, ST_SLAB_MAX_BYTES
    cmp     r8, r9
    jbe     .ser_ok
    inc     qword [r11 + rax*8]
    mov     qword [r10 + rax*8], 0
.ser_ok:
    ret

; Internal: stream raw host buffer [rsi..rsi+rdx) to GPU dst_va [rdi] via 4 MiB st_stage_va
_st_dma_stream:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi                    ; gpu_dst
    mov     r12, rsi                    ; host_src
    mov     r13, rdx                    ; rem
.ds_lp:
    test    r13, r13
    jz      .ds_done
    mov     rcx, r13
    cmp     rcx, ST_STAGE_BYTES
    jbe     .ds_ok
    mov     rcx, ST_STAGE_BYTES
.ds_ok:
    cld
    push    rcx
    mov     rdi, [rel st_stage_va]
    mov     rsi, r12
    rep     movsb
    sfence
    pop     rdx
    push    rdx
    mov     rdi, rbx
    mov     rsi, [rel st_stage_va]
    call    gpu_dma_copy
    pop     rax
    add     rbx, rax
    add     r12, rax
    sub     r13, rax
    jmp     .ds_lp
.ds_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: resolve GSLOT* pointer for (rank [edi], lay [esi], slot [edx]) -> rax
_st_gslot_ptr:
    cmp     esi, 64
    jne     .gp_lay
    mov     eax, edi
    shl     rax, 4
    cmp     edx, GL_EMBD
    jne     .gp_on
    lea     rcx, [rel st_gpu_embd]
    add     rax, rcx
    ret
.gp_on:
    cmp     edx, GL_OUT_NORM
    jne     .gp_lm
    lea     rcx, [rel st_gpu_out_norm]
    add     rax, rcx
    ret
.gp_lm:
    cmp     edx, GL_LMHEAD
    jne     .gp_pm
    lea     rcx, [rel st_gpu_lmhead]
    add     rax, rcx
    ret
.gp_pm:
    lea     rcx, [rel st_gpu_perm_lut]
    add     rax, rcx
    ret
.gp_lay:
    mov     eax, edi
    shl     eax, 6
    add     eax, esi
    shl     rax, 8
    mov     ecx, edx
    shl     rcx, 4
    add     rax, rcx
    lea     rcx, [rel st_gpu_layers]
    add     rax, rcx
    ret

; Internal: build unified 2D tile-loop descriptor into [rdi]:
;   [+0]  u32 n_bg      [+4]  u32 bg_stride   [+8]  u32 bg_off
;   [+12] u32 bg_len    [+16] u32 bm_inc
;   [+20] u32 n_sg      [+24] u32 sg_stride   [+28] u32 sg_off
;   [+32] u32 sg_len    [+36] u32 full_nsb
; Args: dst [rdi], M_tiles [esi], n_sb [edx], shard_mode [ecx], rank [r8d]
_st_build_tile_plan:
    ; Default: SH_FULL
    mov     dword [rdi + 0], 1          ; n_bg
    mov     dword [rdi + 4], 0          ; bg_stride
    mov     dword [rdi + 8], 0          ; bg_off
    mov     [rdi + 12], esi             ; bg_len = M_tiles
    mov     dword [rdi + 16], 1         ; bm_inc = 1
    mov     dword [rdi + 20], 1         ; n_sg
    mov     dword [rdi + 24], 0         ; sg_stride
    mov     dword [rdi + 28], 0         ; sg_off
    mov     [rdi + 32], edx             ; sg_len = n_sb
    mov     [rdi + 36], edx             ; full_nsb

    cmp     ecx, SH_FULL
    je      .btp_done
    cmp     ecx, SH_ROW_HALF
    je      .btp_row_half
    cmp     ecx, SH_COL_HALF
    je      .btp_col_half
    cmp     ecx, SH_ROW_VPERM
    je      .btp_row_vperm
    cmp     ecx, SH_COL_VPERM
    je      .btp_col_vperm
    cmp     ecx, SH_QKV_VPERM
    je      .btp_qkv_vperm
    cmp     ecx, SH_FRSPEC_EO
    je      .btp_frspec_eo
    jmp     .btp_row_half

.btp_row_vperm:
    ; 6 groups along M_tiles -> {0,2,4} (rank 0) or {1,3,5} (rank 1); fallback SH_ROW_HALF if M_tiles % 6 != 0
    mov     eax, esi
    xor     edx, edx
    mov     r9d, 6
    div     r9d
    test    edx, edx
    jnz     .btp_row_half
    test    eax, eax
    jz      .btp_row_half
    mov     dword [rdi + 0], 3          ; n_bg = 3
    lea     r9d, [eax * 2]
    mov     [rdi + 4], r9d              ; bg_stride = 2*g
    xor     r9d, r9d
    test    r8d, r8d
    cmovnz  r9d, eax
    mov     [rdi + 8], r9d              ; bg_off = rank * g
    mov     [rdi + 12], eax             ; bg_len = g
    ret

.btp_qkv_vperm:
    ; 10 groups along M_tiles -> {0,2,4,6,8} (rank 0) or {1,3,5,7,9} (rank 1)
    mov     eax, esi
    xor     edx, edx
    mov     r9d, 10
    div     r9d
    test    edx, edx
    jnz     .btp_row_half
    test    eax, eax
    jz      .btp_row_half
    mov     dword [rdi + 0], 5          ; n_bg = 5
    lea     r9d, [eax * 2]
    mov     [rdi + 4], r9d              ; bg_stride = 2*g
    xor     r9d, r9d
    test    r8d, r8d
    cmovnz  r9d, eax
    mov     [rdi + 8], r9d              ; bg_off = rank * g
    mov     [rdi + 12], eax             ; bg_len = g
    ret

.btp_frspec_eo:
    ; Even/odd 32-row tile striping: bm = rank, rank+2, ... (fallback SH_ROW_HALF if odd M_tiles)
    test    esi, 1
    jnz     .btp_row_half
    mov     eax, esi
    shr     eax, 1
    mov     [rdi + 8], r8d              ; bg_off = rank (0 or 1)
    mov     [rdi + 12], eax             ; bg_len = M_tiles / 2
    mov     dword [rdi + 16], 2         ; bm_inc = 2
    ret

.btp_row_half:
    mov     eax, esi
    shr     eax, 1
    xor     r9d, r9d
    test    r8d, r8d
    cmovnz  r9d, eax
    mov     [rdi + 8], r9d
    mov     [rdi + 12], eax
    ret

.btp_col_vperm:
    ; 6 groups along n_sb -> {0,2,4} (rank 0) or {1,3,5} (rank 1); fallback SH_COL_HALF if n_sb % 6 != 0
    mov     eax, [rdi + 36]             ; full_nsb
    xor     edx, edx
    mov     r9d, 6
    div     r9d
    test    edx, edx
    jnz     .btp_col_half
    test    eax, eax
    jz      .btp_col_half
    mov     dword [rdi + 20], 3         ; n_sg = 3
    lea     r9d, [eax * 2]
    mov     [rdi + 24], r9d             ; sg_stride = 2*g
    xor     r9d, r9d
    test    r8d, r8d
    cmovnz  r9d, eax
    mov     [rdi + 28], r9d             ; sg_off = rank * g
    mov     [rdi + 32], eax             ; sg_len = g
    ret

.btp_col_half:
    mov     eax, [rdi + 36]
    shr     eax, 1
    xor     r9d, r9d
    test    r8d, r8d
    cmovnz  r9d, eax
    mov     [rdi + 28], r9d
    mov     [rdi + 32], eax
.btp_done:
    ret

; Internal: upload ONE logical slot for rank [edi], lay [esi], slot [edx], n_ranks [ecx]
; Batches tile interleaves up to ST_STAGE_BYTES (4 MiB) before gpu_dma_copy!
_st_upload_one_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168
    ; Stack locals:
    ;   [rsp+0]   u32 rank        [rsp+4]   u32 lay        [rsp+8]   u32 slot     [rsp+12] u32 n_ranks
    ;   [rsp+16]  u64 local_bytes [rsp+24]  u64 gpu_va     [rsp+32]  u64 gslot_ptr
    ;   [rsp+40]  u32 shard_mode  [rsp+44]  u32 kind       [rsp+48]  u32 qtype    [rsp+52] u32 local_sb
    ;   [rsp+56]  u64 map_ptr     [rsp+64]  u64 cur_gpu_va [rsp+72]  u64 stage_off
    ;   [rsp+80..119] TilePlan (40 bytes)
    ;   [rsp+120] u32 bg          [rsp+124] u32 bi         [rsp+128] u32 sg       [rsp+132] u32 si
    ;   [rsp+136] u32 cur_bm      [rsp+140] u32 tile_bytes [rsp+144] u64 src_a    [rsp+152] u64 src_b
    ;   [rsp+160] u64 src_c
    mov     [rsp + 0], edi
    mov     [rsp + 4], esi
    mov     [rsp + 8], edx
    mov     [rsp + 12], ecx

    mov     edi, esi
    mov     esi, edx
    mov     edx, ecx
    call    _st_slot_info               ; rax=local_bytes, ecx=qtype, r8d=kind, r9d=local_sb
    test    rax, rax
    jz      .uo_ok
    mov     [rsp + 16], rax
    mov     [rsp + 48], ecx
    mov     [rsp + 44], r8d
    mov     [rsp + 52], r9d

    mov     eax, SH_FULL
    cmp     dword [rsp + 12], 2
    jne     .uo_sm_ok
    mov     edi, [rsp + 4]
    mov     esi, [rsp + 8]
    call    _st_slot_shard_mode
.uo_sm_ok:
    mov     [rsp + 40], eax

    ; GDN ALPHA+BETA contiguity guard (48*5120*2 = 491,520 B)
    cmp     dword [rsp + 4], 64
    jae     .uo_no_ab_guard
    mov     eax, [rsp + 4]
    and     eax, 3
    cmp     eax, 3
    je      .uo_no_ab_guard
    cmp     dword [rsp + 8], SL_GDN_ALPHA
    jne     .uo_no_ab_guard
    mov     edi, [rsp + 0]
    mov     rsi, 491520
    cmp     dword [rsp + 12], 1
    jne     .uo_ab_sz_ok
    mov     rsi, 983040
.uo_ab_sz_ok:
    call    _st_slab_ensure_room
.uo_no_ab_guard:
    ; Experiment G4 (--embed-host): allocate GL_EMBD ONCE on Socket-0 NUMA Node 0 pinned host memory!
    cmp     dword [rel g_embed_host], 0
    je      .uo_alloc_vram
    cmp     dword [rsp + 4], 64
    jne     .uo_alloc_vram
    cmp     dword [rsp + 8], GL_EMBD
    jne     .uo_alloc_vram
    cmp     dword [rsp + 0], 0
    je      .uo_embd_host_r0
    ; Rank 1: reuse rank 0's shared Dual-GPU pinned host GSLOT!
    lea     rsi, [rel st_gpu_embd]
    lea     rdi, [rsi + GSLOT_SIZE]
    mov     rax, [rsi + 0]
    mov     [rdi + 0], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    jmp     .uo_ok
.uo_embd_host_r0:
    sub     rsp, 16
    mov     qword [rsp], 1              ; Node 0
    mov     eax, 238                    ; SYS_set_mempolicy
    mov     edi, 2                      ; MPOL_BIND
    mov     rsi, rsp
    mov     edx, 64
    syscall
    mov     rdi, [rsp + 16 + 16]        ; local_bytes
    mov     rsi, (ST_GPU_ALLOC_SYSMEM | ST_GPU_ALLOC_CPU | ST_GPU_ALLOC_CACHED)
    call    gpu_alloc
    mov     r12, rax
    mov     eax, 238
    xor     edi, edi                    ; MPOL_DEFAULT
    xor     esi, esi
    xor     edx, edx
    syscall
    add     rsp, 16
    mov     [rel st_embd_host_va], r12
    mov     rax, r12
    jmp     .uo_alloc_done
.uo_alloc_vram:
    ; Allocate HBM2 slice & populate GSLOT
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 16]
    call    _st_slab_alloc
.uo_alloc_done:
    test    rax, rax
    jz      .uo_err
    mov     [rsp + 24], rax

    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    mov     edx, [rsp + 8]
    call    _st_gslot_ptr
    mov     [rsp + 32], rax
    mov     rcx, [rsp + 24]
    mov     [rax + GSLOT_VA], rcx
    mov     edx, [rsp + 48]
    mov     [rax + GSLOT_QTYPE], edx
    mov     ecx, [rsp + 52]
    mov     [rax + GSLOT_SB], ecx       ; exact superblock/element count!

    ; Locate st_slot_map entry for this (lay, slot)
    mov     eax, [rsp + 4]
    shl     eax, 4
    add     eax, [rsp + 8]
    imul    eax, eax, 5
    lea     rcx, [rel st_slot_map]
    lea     rcx, [rcx + rax*4]
    mov     [rsp + 56], rcx

    mov     eax, [rsp + 44]             ; kind
    cmp     eax, 1
    je      .uo_vfp6_tri
    cmp     eax, 2
    je      .uo_i8_pair

    ; --- Kind 3: Standalone tensor (F32, F16, U32 perm_to_vocab, pre-packed .vfp6/.i8g64) ---
    mov     eax, [rcx + ST_ROLE_FULL * 4]
    shl     rax, 8
    lea     rdx, [rel st_tensors]
    add     rdx, rax                    ; rdx = TREC*

    ; If pre-packed .vfp6 or .i8g64 with 2D+ shape [M_tiles, n_sb, ...], route through unified batched tile planner!
    mov     eax, [rsp + 48]
    cmp     eax, QT_VFP6_RD32
    je      .uo_prepacked_chk
    cmp     eax, QT_I8G64_RD32
    je      .uo_prepacked_chk
    jmp     .uo_raw_std

.uo_prepacked_chk:
    cmp     dword [rdx + TREC_NDIM], 2
    jb      .uo_raw_std
    mov     r10d, 6400
    cmp     dword [rsp + 48], QT_VFP6_RD32
    je      .uo_pp_szok
    mov     r10d, 8448
.uo_pp_szok:
    mov     [rsp + 140], r10d           ; tile_bytes
    mov     rax, [rdx + TREC_DATA]
    mov     [rsp + 144], rax            ; src_a = prepacked base
    mov     esi, [rdx + TREC_SHAPE + 0]
    mov     ecx, 1
    cmp     dword [rdx + TREC_NDIM], 3
    jb      .uo_pp_shok
    mov     ecx, [rdx + TREC_SHAPE + 4]
.uo_pp_shok:
    test    esi, esi
    jz      .uo_raw_std
    test    ecx, ecx
    jz      .uo_raw_std
    lea     rdi, [rsp + 80]
    mov     edx, ecx                    ; n_sb
    mov     ecx, [rsp + 40]             ; shard_mode
    mov     r8d, [rsp + 0]              ; rank
    call    _st_build_tile_plan
    jmp     .uo_tile_run

.uo_raw_std:
    test    dword [rdx + TREC_FLAGS], TFLAG_PLUS1
    jnz     .uo_raw_plus1
    test    dword [rdx + TREC_FLAGS], TFLAG_NEG_EXP
    jnz     .uo_raw_neg_exp

    ; Special case 1: GL_PERM_LUT under TP=2 -> skip re-perm if already interleaved_even_odd!
    cmp     dword [rsp + 4], 64
    jne     .uo_raw_chk_conv
    cmp     dword [rsp + 8], GL_PERM_LUT
    jne     .uo_raw_chk_conv
    cmp     dword [rel st_frspec_pre_sharded], 0
    jne     .uo_raw_go_direct
    cmp     dword [rsp + 12], 2
    jne     .uo_raw_go_direct
    ; Verify vocab_size divisible by 64 (even/odd 32-entry blocks) & fits in ST_STAGE_BYTES (248320*4 = 993KB << 4MiB)
    mov     r12, [rdx + TREC_NBYTES]
    cmp     r12, ST_STAGE_BYTES
    ja      .uo_raw_go_direct
    test    r12, 255                    ; multiple of 64 * 4B = 256B?
    jnz     .uo_raw_go_direct
    ; Permute into st_stage_va: first half = even 128B blocks, second half = odd 128B blocks!
    mov     rsi, [rdx + TREC_DATA]
    mov     r8, r12
    shr     r8, 8                       ; n_pairs = nbytes / 256
    mov     r9, r12
    shr     r9, 1                       ; half_bytes = nbytes / 2
    mov     rdi, [rel st_stage_va]      ; even dst
    lea     rbx, [rdi + r9]             ; odd dst
    xor     r10, r10
    cld
.uo_perm_lp:
    cmp     r10, r8
    jae     .uo_perm_dma
    mov     rcx, 128 / 8
    rep     movsq                       ; even 32 u32s -> first half
    xchg    rdi, rbx
    mov     rcx, 128 / 8
    rep     movsq                       ; odd 32 u32s -> second half
    xchg    rdi, rbx
    inc     r10
    jmp     .uo_perm_lp
.uo_perm_dma:
    sfence
    mov     rdi, [rsp + 24]
    mov     rsi, [rel st_stage_va]
    mov     rdx, r12
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_raw_plus1:
    mov     rsi, [rdx + TREC_DATA]
    mov     r12, [rdx + TREC_NBYTES]
    cmp     r12, ST_STAGE_BYTES
    ja      .uo_err
    mov     rcx, r12
    shr     rcx, 2
    mov     rdi, [rel st_stage_va]
    movss   xmm1, [rel st_f32_one]
    xor     r8, r8
.uo_p1_lp:
    cmp     r8, rcx
    jae     .uo_p1_dma
    movss   xmm0, [rsi + r8*4]
    addss   xmm0, xmm1
    movss   [rdi + r8*4], xmm0
    inc     r8
    jmp     .uo_p1_lp
.uo_p1_dma:
    sfence
    mov     rdi, [rsp + 24]
    mov     rsi, [rel st_stage_va]
    mov     rdx, r12
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_raw_neg_exp:
    cmp     qword [rdx + TREC_NBYTES], 192
    jb      .uo_err
    mov     rsi, [rdx + TREC_DATA]
    mov     rdi, [rel st_stage_va]
    mov     r10d, 48
    cmp     dword [rsp + 12], 2
    jne     .uo_ne_go
    mov     r10d, 24
.uo_ne_go:
    mov     r8d, [rsp + 0]
    imul    r8d, 24
    lea     r9, [rel st_hfv_lut]
    xor     ecx, ecx
.uo_ne_lp:
    cmp     ecx, r10d
    jae     .uo_ne_dma
    mov     eax, ecx
    cmp     dword [rsp + 12], 2
    jne     .uo_ne_idx_ok
    movzx   eax, byte [r9 + rcx]
    add     eax, r8d
.uo_ne_idx_ok:
    fld     dword [rsi + rax*4]
    fldl2e
    fmulp   st1, st0
    fld     st0
    frndint
    fsub    st1, st0
    fxch    st1
    f2xm1
    fld1
    faddp   st1, st0
    fscale
    fstp    st1
    fchs
    fstp    dword [rdi + rcx*4]
    inc     ecx
    jmp     .uo_ne_lp
.uo_ne_dma:
    sfence
    mov     rdi, [rsp + 24]
    mov     rsi, [rel st_stage_va]
    lea     edx, [r10d * 4]
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_raw_chk_conv:
    cmp     dword [rsp + 40], SH_CONV_QKV_VPERM_T
    je      .uo_conv_enter
    cmp     dword [rsp + 12], 1
    jne     .uo_raw_chk_hf_rvp
    cmp     dword [rsp + 4], 64
    jae     .uo_raw_chk_hf_rvp
    mov     eax, [rsp + 4]
    and     eax, 3
    cmp     eax, 3
    je      .uo_raw_chk_hf_rvp
    cmp     dword [rsp + 8], SL_GDN_CONV
    jne     .uo_raw_chk_hf_rvp
    test    dword [rdx + TREC_FLAGS], TFLAG_HF_VPERM
    jz      .uo_raw_chk_hf_rvp
.uo_conv_enter:
    test    dword [rdx + TREC_FLAGS], TFLAG_HF_VPERM
    jnz     .uo_conv_hf
    cmp     qword [rdx + TREC_NBYTES], 163840
    jne     .uo_raw_row_half
    mov     r14, [rdx + TREC_DATA]
    mov     rdi, [rel st_stage_va]
    mov     r8d, [rsp + 0]              ; rank (0 or 1)
    xor     r9d, r9d                    ; blk_i = 0..4
    xor     r10d, r10d                  ; ch = 0..5119
.uo_cvt_blk:
    lea     rax, [r9*2 + r8]
    shl     rax, 14                     ; * 1024 * 16 B
    lea     rsi, [r14 + rax]
    mov     ecx, 1024
.uo_cvt_row:
    mov     eax, [rsi + 0]
    mov     [rdi + r10*4 + 0], eax
    mov     eax, [rsi + 4]
    mov     [rdi + r10*4 + 20480], eax
    mov     eax, [rsi + 8]
    mov     [rdi + r10*4 + 40960], eax
    mov     eax, [rsi + 12]
    mov     [rdi + r10*4 + 61440], eax
    add     rsi, 16
    inc     r10
    dec     ecx
    jnz     .uo_cvt_row
    inc     r9d
    cmp     r9d, 5
    jl      .uo_cvt_blk
    sfence
    mov     rdi, [rsp + 24]
    mov     rsi, [rel st_stage_va]
    mov     edx, 81920
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_conv_hf:
    mov     r14, [rdx + TREC_DATA]
    mov     r15d, [rdx + TREC_DTYPE]
    mov     rax, 163840
    cmp     r15d, ST_DT_F16
    jne     .uo_chf_chk_sz
    mov     rax, 81920
.uo_chf_chk_sz:
    cmp     [rdx + TREC_NBYTES], rax
    jb      .uo_err
    mov     rdi, [rel st_stage_va]
    mov     r8d, [rsp + 0]
    lea     r11, [rel st_hfv_lut]
    mov     ebp, 10240
    cmp     dword [rsp + 12], 2
    jne     .uo_chf_cnt_ok
    mov     ebp, 5120
.uo_chf_cnt_ok:
    mov     ebx, ebp
    shl     ebx, 2
    xor     r10d, r10d
.uo_chf_lp:
    cmp     r10d, ebp
    jae     .uo_chf_dma
    mov     eax, r10d
    cmp     dword [rsp + 12], 2
    jne     .uo_chf_got_src
    cmp     r10d, 1024
    jae     .uo_chf_chk_k
    mov     eax, r8d
    shl     eax, 10
    add     eax, r10d
    jmp     .uo_chf_got_src
.uo_chf_chk_k:
    cmp     r10d, 2048
    jae     .uo_chf_v
    mov     eax, r8d
    shl     eax, 10
    lea     eax, [eax + r10d + 1024]
    jmp     .uo_chf_got_src
.uo_chf_v:
    lea     ecx, [r10d - 2048]
    mov     edx, ecx
    shr     edx, 7
    and     ecx, 127
    movzx   eax, byte [r11 + rdx]
    imul    edx, r8d, 24
    add     eax, edx
    shl     eax, 7
    lea     eax, [eax + ecx + 4096]
.uo_chf_got_src:
    lea     r9, [rdi + r10*4]
    cmp     r15d, ST_DT_F16
    je      .uo_chf_f16
    shl     rax, 4
    lea     rsi, [r14 + rax]
    mov     eax, [rsi + 0]
    mov     [r9], eax
    add     r9, rbx
    mov     eax, [rsi + 4]
    mov     [r9], eax
    add     r9, rbx
    mov     eax, [rsi + 8]
    mov     [r9], eax
    add     r9, rbx
    mov     eax, [rsi + 12]
    mov     [r9], eax
    jmp     .uo_chf_nxt
.uo_chf_f16:
    shl     rax, 3
    lea     rsi, [r14 + rax]
    push    rdi
    movzx   edi, word [rsi + 0]
    call    _st_f16_to_f32
    pop     rdi
    mov     [r9], eax
    add     r9, rbx
    push    rdi
    movzx   edi, word [rsi + 2]
    call    _st_f16_to_f32
    pop     rdi
    mov     [r9], eax
    add     r9, rbx
    push    rdi
    movzx   edi, word [rsi + 4]
    call    _st_f16_to_f32
    pop     rdi
    mov     [r9], eax
    add     r9, rbx
    push    rdi
    movzx   edi, word [rsi + 6]
    call    _st_f16_to_f32
    pop     rdi
    mov     [r9], eax
.uo_chf_nxt:
    inc     r10d
    jmp     .uo_chf_lp
.uo_chf_dma:
    sfence
    mov     rdi, [rsp + 24]
    mov     rsi, [rel st_stage_va]
    lea     edx, [ebx * 4]
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_raw_chk_hf_rvp:
    cmp     dword [rsp + 40], SH_ROW_VPERM
    jne     .uo_raw_chk_modes
    test    dword [rdx + TREC_FLAGS], TFLAG_HF_VPERM
    jz      .uo_raw_chk_modes
    mov     rax, [rdx + TREC_NBYTES]
    xor     edx, edx
    mov     rcx, 48
    div     rcx
    test    rdx, rdx
    jnz     .uo_raw_chk_modes
    mov     r14, rax
    imul    r12, rax, 24
    cmp     r12, ST_STAGE_BYTES
    ja      .uo_err
    mov     rcx, [rsp + 56]
    mov     eax, [rcx + ST_ROLE_FULL * 4]
    shl     rax, 8
    lea     rdx, [rel st_tensors]
    mov     rbp, [rdx + rax + TREC_DATA]
    mov     rdi, [rel st_stage_va]
    mov     r8d, [rsp + 0]
    imul    r8d, 24
    lea     r9, [rel st_hfv_lut]
    xor     r10d, r10d
    cld
.uo_hfrvp_lp:
    cmp     r10d, 24
    jae     .uo_hfrvp_dma
    movzx   eax, byte [r9 + r10]
    add     eax, r8d
    imul    rax, r14
    lea     rsi, [rbp + rax]
    mov     rcx, r14
    rep     movsb
    inc     r10d
    jmp     .uo_hfrvp_lp
.uo_hfrvp_dma:
    sfence
    mov     rdi, [rsp + 24]
    mov     rsi, [rel st_stage_va]
    mov     rdx, r12
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_raw_chk_modes:
    mov     rsi, [rdx + TREC_DATA]
    mov     r12, [rdx + TREC_NBYTES]
    mov     eax, [rsp + 40]
    cmp     eax, SH_FULL
    je      .uo_raw_go
    cmp     eax, SH_ROW_VPERM
    je      .uo_raw_row_vperm
    cmp     eax, SH_QKV_VPERM
    je      .uo_raw_qkv_vperm
    cmp     eax, SH_COL_VPERM
    je      .uo_raw_col_vperm
    cmp     eax, SH_COL_HALF
    je      .uo_raw_col_half
.uo_raw_row_half:
    mov     rsi, [rdx + TREC_DATA]
    mov     r12, [rdx + TREC_NBYTES]
    shr     r12, 1
    cmp     dword [rsp + 0], 1
    jne     .uo_raw_go
    add     rsi, r12
    jmp     .uo_raw_go

.uo_raw_row_vperm:
    ; 6 equal row-groups: {0,2,4} (rank 0) or {1,3,5} (rank 1); fallback SH_ROW_HALF if not divisible by 6
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 6
    div     rcx
    test    rdx, rdx
    jnz     .uo_raw_row_half
    mov     r14, rax                    ; grp_bytes
    mov     rbx, [rsp + 24]             ; dst_gpu_va
    mov     rbp, rsi                    ; host_base
    cmp     dword [rsp + 0], 1
    jne     .uo_rvp_go
    add     rbp, r14
.uo_rvp_go:
    mov     r13d, 3
.uo_rvp_lp:
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r14
    call    _st_dma_stream
    add     rbx, r14
    lea     rbp, [rbp + r14*2]
    dec     r13d
    jnz     .uo_rvp_lp
    jmp     .uo_ok

.uo_raw_qkv_vperm:
    ; 10 equal row-groups: {0,2,4,6,8} (rank 0) or {1,3,5,7,9} (rank 1)
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    test    rdx, rdx
    jnz     .uo_raw_row_half
    mov     r14, rax
    mov     rbx, [rsp + 24]
    mov     rbp, rsi
    cmp     dword [rsp + 0], 1
    jne     .uo_qvp_go
    add     rbp, r14
.uo_qvp_go:
    mov     r13d, 5
.uo_qvp_lp:
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r14
    call    _st_dma_stream
    add     rbx, r14
    lea     rbp, [rbp + r14*2]
    dec     r13d
    jnz     .uo_qvp_lp
    jmp     .uo_ok

.uo_raw_col_vperm:
    ; 2D [M_rows, row_bytes] with 6 col-groups/row, batched into 4 MiB st_stage_va!
    cmp     dword [rdx + TREC_NDIM], 2
    jb      .uo_raw_row_half
    mov     r13d, [rdx + TREC_SHAPE]
    test    r13d, r13d
    jz      .uo_raw_row_half
    mov     rax, r12
    xor     edx, edx
    div     r13                         ; rax = row_bytes
    mov     r14, rax
    xor     edx, edx
    mov     rcx, 6
    div     rcx                         ; rax = grp_bytes
    test    rdx, rdx
    jnz     .uo_raw_col_half_rdx
    test    rax, rax
    jz      .uo_raw_row_half
    mov     r15, rax                    ; grp_bytes
    lea     r12, [r15 + r15*2]          ; out_row_bytes = 3 * grp_bytes
    mov     rbx, [rsp + 24]             ; cur_gpu_va
    mov     rbp, rsi                    ; host_row_ptr
    cmp     dword [rsp + 0], 1
    jne     .uo_cvp_go
    add     rbp, r15
.uo_cvp_go:
    xor     r8, r8                      ; stage_off
    cld
.uo_cvp_lp:
    test    r13d, r13d
    jz      .uo_cvp_flush
    lea     rax, [r8 + r12]
    cmp     rax, ST_STAGE_BYTES
    jbe     .uo_cvp_cp
    sfence
    push    r8
    mov     rdi, rbx
    mov     rsi, [rel st_stage_va]
    mov     rdx, r8
    call    gpu_dma_copy
    pop     r8
    add     rbx, r8
    xor     r8, r8
.uo_cvp_cp:
    mov     rdi, [rel st_stage_va]
    add     rdi, r8
    mov     rsi, rbp
    mov     rcx, r15
    rep     movsb
    lea     rsi, [rbp + r15*2]
    mov     rcx, r15
    rep     movsb
    lea     rsi, [rbp + r15*4]
    mov     rcx, r15
    rep     movsb
    add     r8, r12
    add     rbp, r14
    dec     r13d
    jmp     .uo_cvp_lp
.uo_cvp_flush:
    test    r8, r8
    jz      .uo_ok
    sfence
    mov     rdi, rbx
    mov     rsi, [rel st_stage_va]
    mov     rdx, r8
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_raw_col_half_rdx:
    ; reload TREC* in rdx
    mov     rcx, [rsp + 56]
    mov     eax, [rcx + ST_ROLE_FULL * 4]
    shl     rax, 8
    lea     rdx, [rel st_tensors]
    add     rdx, rax
    mov     rsi, [rdx + TREC_DATA]
    mov     r12, [rdx + TREC_NBYTES]
.uo_raw_col_half:
    ; Fix: require ndim >= 2 and half_row_bytes > 0 (prevents 1D silent 0-byte upload!)
    cmp     dword [rdx + TREC_NDIM], 2
    jb      .uo_raw_row_half
    mov     r13d, [rdx + TREC_SHAPE]
    test    r13d, r13d
    jz      .uo_raw_row_half
    mov     rax, r12
    xor     edx, edx
    div     r13                         ; rax = row_bytes
    mov     r14, rax
    shr     rax, 1                      ; half_row_bytes
    test    rax, rax
    jz      .uo_raw_row_half
    mov     r15, rax
    mov     rbx, [rsp + 24]
    mov     rbp, rsi
    cmp     dword [rsp + 0], 1
    jne     .uo_col_go
    add     rbp, r15
.uo_col_go:
    ; Batch col-half rows into 4 MiB st_stage_va if half_row_bytes <= ST_STAGE_BYTES
    cmp     r15, ST_STAGE_BYTES
    ja      .uo_col_big_lp
    xor     r8, r8                      ; stage_off
    cld
.uo_col_bat_lp:
    test    r13d, r13d
    jz      .uo_col_bat_flush
    lea     rax, [r8 + r15]
    cmp     rax, ST_STAGE_BYTES
    jbe     .uo_col_bat_cp
    sfence
    push    r8
    mov     rdi, rbx
    mov     rsi, [rel st_stage_va]
    mov     rdx, r8
    call    gpu_dma_copy
    pop     r8
    add     rbx, r8
    xor     r8, r8
.uo_col_bat_cp:
    mov     rdi, [rel st_stage_va]
    add     rdi, r8
    mov     rsi, rbp
    mov     rcx, r15
    rep     movsb
    add     r8, r15
    add     rbp, r14
    dec     r13d
    jmp     .uo_col_bat_lp
.uo_col_bat_flush:
    test    r8, r8
    jz      .uo_ok
    sfence
    mov     rdi, rbx
    mov     rsi, [rel st_stage_va]
    mov     rdx, r8
    call    gpu_dma_copy
    jmp     .uo_ok

.uo_col_big_lp:
    test    r13d, r13d
    jz      .uo_ok
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r15
    call    _st_dma_stream
    add     rbx, r15
    add     rbp, r14
    dec     r13d
    jmp     .uo_col_big_lp

.uo_raw_go_direct:
    mov     rsi, [rdx + TREC_DATA]
.uo_raw_go:
    mov     rdi, [rsp + 24]
    mov     rdx, [rsp + 16]
    call    _st_dma_stream
    jmp     .uo_ok

.uo_vfp6_tri:
    mov     r8d, [rcx + ST_ROLE_VFP6_LO4 * 4]
    mov     r9d, [rcx + ST_ROLE_VFP6_HI2 * 4]
    mov     r10d, [rcx + ST_ROLE_SCALES * 4]
    shl     r8, 8
    shl     r9, 8
    shl     r10, 8
    lea     rax, [rel st_tensors]
    lea     rdi, [rax + r8]
    lea     rsi, [rax + r9]
    lea     rdx, [rax + r10]
    push    rax
    push    rsi
    push    rdx
    push    r8
    mov     rsi, rdx
    xor     edx, edx
    call    _st_is_hf_2d
    mov     ecx, eax
    pop     r8
    pop     rdx
    pop     rsi
    pop     rax
    test    ecx, ecx
    jz      .uo_vfp6_pretiled
    xor     ecx, ecx
    mov     r8, rsp
    call    _st_pack_2d_rd32
    jmp     .uo_ok
.uo_vfp6_pretiled:
    mov     rdx, [rax + r8 + TREC_DATA]
    mov     [rsp + 144], rdx
    mov     rdx, [rax + r9 + TREC_DATA]
    mov     [rsp + 152], rdx
    mov     rdx, [rax + r10 + TREC_DATA]
    mov     [rsp + 160], rdx
    mov     dword [rsp + 140], 6400

    mov     rbp, [rax + r8 + TREC_NBYTES]
    shr     rbp, 12                     ; total_tiles
    mov     esi, [rax + r8 + TREC_SHAPE + 0]
    mov     edx, [rax + r8 + TREC_SHAPE + 4]
    cmp     dword [rax + r8 + TREC_NDIM], 3
    jae     .uo_vfp6_shok
    mov     esi, ebp
    mov     edx, 1
.uo_vfp6_shok:
    test    esi, esi
    jz      .uo_vfp6_flat_fb
    test    edx, edx
    jnz     .uo_vfp6_plan
.uo_vfp6_flat_fb:
    mov     esi, ebp
    mov     edx, 1
.uo_vfp6_plan:
    lea     rdi, [rsp + 80]
    mov     ecx, [rsp + 40]
    mov     r8d, [rsp + 0]
    call    _st_build_tile_plan
    jmp     .uo_tile_run

.uo_i8_pair:
    mov     r8d, [rcx + ST_ROLE_I8_Q8 * 4]
    mov     r10d, [rcx + ST_ROLE_SCALES * 4]
    shl     r8, 8
    shl     r10, 8
    lea     rax, [rel st_tensors]
    lea     rdi, [rax + r8]
    xor     esi, esi
    lea     rdx, [rax + r10]
    push    rax
    push    rdx
    push    r8
    mov     rsi, rdx
    mov     edx, 1
    call    _st_is_hf_2d
    mov     ecx, eax
    pop     r8
    pop     rdx
    pop     rax
    xor     esi, esi
    test    ecx, ecx
    jz      .uo_i8_pretiled
    mov     ecx, 1
    mov     r8, rsp
    call    _st_pack_2d_rd32
    jmp     .uo_ok
.uo_i8_pretiled:
    mov     rdx, [rax + r8 + TREC_DATA]
    mov     [rsp + 144], rdx
    mov     rdx, [rax + r10 + TREC_DATA]
    mov     [rsp + 160], rdx
    mov     dword [rsp + 140], 8448

    mov     rbp, [rax + r8 + TREC_NBYTES]
    shr     rbp, 13                     ; total_tiles
    mov     esi, [rax + r8 + TREC_SHAPE + 0]
    mov     edx, [rax + r8 + TREC_SHAPE + 4]
    cmp     dword [rax + r8 + TREC_NDIM], 3
    jae     .uo_i8_shok
    mov     esi, ebp
    mov     edx, 1
.uo_i8_shok:
    test    esi, esi
    jz      .uo_i8_flat_fb
    test    edx, edx
    jnz     .uo_i8_plan
.uo_i8_flat_fb:
    mov     esi, ebp
    mov     edx, 1
.uo_i8_plan:
    lea     rdi, [rsp + 80]
    mov     ecx, [rsp + 40]
    mov     r8d, [rsp + 0]
    call    _st_build_tile_plan

    ; ========================================================================
    ; Unified Batched 4 MiB Tile Uploader (Kind 1 VFP6 / Kind 2 I8G64 / Kind 3 Pre-Packed)
    ; Accumulates interleaved tiles into st_stage_va up to ST_STAGE_BYTES!
    ; ========================================================================
.uo_tile_run:
    mov     rax, [rsp + 24]
    mov     [rsp + 64], rax             ; cur_gpu_va
    mov     qword [rsp + 72], 0         ; stage_off = 0
    mov     dword [rsp + 120], 0        ; bg = 0
    cld

.uo_bg_lp:
    mov     eax, [rsp + 120]
    cmp     eax, [rsp + 80 + 0]         ; bg < n_bg?
    jae     .uo_tile_flush
    mov     dword [rsp + 124], 0        ; bi = 0
.uo_bi_lp:
    mov     eax, [rsp + 124]
    cmp     eax, [rsp + 80 + 12]        ; bi < bg_len?
    jae     .uo_bg_nxt
    ; cur_bm = bg * bg_stride + bg_off + bi * bm_inc
    mov     ecx, [rsp + 120]
    imul    ecx, [rsp + 80 + 4]
    add     ecx, [rsp + 80 + 8]
    imul    eax, [rsp + 80 + 16]
    add     ecx, eax
    mov     [rsp + 136], ecx            ; cur_bm
    mov     dword [rsp + 128], 0        ; sg = 0
.uo_sg_lp:
    mov     eax, [rsp + 128]
    cmp     eax, [rsp + 80 + 20]        ; sg < n_sg?
    jae     .uo_bi_nxt
    mov     dword [rsp + 132], 0        ; si = 0
.uo_si_lp:
    mov     eax, [rsp + 132]
    cmp     eax, [rsp + 80 + 32]        ; si < sg_len?
    jae     .uo_sg_nxt

    ; Flush st_stage_va if stage_off + tile_bytes > ST_STAGE_BYTES
    mov     r10, [rsp + 72]             ; stage_off
    mov     r11d, [rsp + 140]           ; tile_bytes
    lea     rax, [r10 + r11]
    cmp     rax, ST_STAGE_BYTES
    jbe     .uo_tile_pack
    sfence
    mov     rdi, [rsp + 64]
    mov     rsi, [rel st_stage_va]
    mov     rdx, r10
    call    gpu_dma_copy
    mov     r10, [rsp + 72]
    add     [rsp + 64], r10
    mov     qword [rsp + 72], 0
    xor     r10d, r10d

.uo_tile_pack:
    ; sb = sg * sg_stride + sg_off + si; tile_idx (rbx) = cur_bm * full_nsb + sb
    mov     eax, [rsp + 128]
    imul    eax, [rsp + 80 + 24]
    add     eax, [rsp + 80 + 28]
    add     eax, [rsp + 132]            ; sb
    mov     ebx, [rsp + 136]            ; cur_bm
    imul    ebx, [rsp + 80 + 36]        ; cur_bm * full_nsb
    add     ebx, eax                    ; tile_idx (zero-extended into rbx)

    mov     rdi, [rel st_stage_va]
    add     rdi, r10                    ; dst inside batched staging buffer!
    mov     eax, [rsp + 44]             ; kind
    cmp     eax, 1
    je      .uo_pk_vfp6
    cmp     eax, 2
    je      .uo_pk_i8

    ; Kind 3: pre-packed .vfp6 (6400 B) or .i8g64 (8448 B)
    mov     ecx, [rsp + 140]            ; tile_bytes
    mov     rax, rbx
    imul    rax, rcx
    mov     rsi, [rsp + 144]
    add     rsi, rax
    shr     rcx, 3
    rep     movsq
    jmp     .uo_pk_adv

.uo_pk_vfp6:
    ; Interleave 8 sub-blocks of (512B lo4 + 256B hi2) + 256B scales = 6,400 B!
    mov     rax, rbx
    shl     rax, 12                     ; tile * 4096
    mov     r8, [rsp + 144]
    add     r8, rax
    mov     rax, rbx
    shl     rax, 11                     ; tile * 2048
    mov     r9, [rsp + 152]
    add     r9, rax
    xor     edx, edx
.uo_pk_vsub:
    mov     rsi, r8
    mov     rcx, 512 / 8
    rep     movsq
    add     r8, 512
    mov     rsi, r9
    mov     rcx, 256 / 8
    rep     movsq
    add     r9, 256
    inc     edx
    cmp     edx, 8
    jb      .uo_pk_vsub
    mov     rax, rbx
    shl     rax, 8                      ; tile * 256
    mov     rsi, [rsp + 160]
    add     rsi, rax
    mov     rcx, 256 / 8
    rep     movsq
    jmp     .uo_pk_adv

.uo_pk_i8:
    ; Interleave 8192 B q8 + 256 B scales = 8,448 B!
    mov     rax, rbx
    shl     rax, 13
    mov     rsi, [rsp + 144]
    add     rsi, rax
    mov     rcx, 8192 / 8
    rep     movsq
    mov     rax, rbx
    shl     rax, 8
    mov     rsi, [rsp + 160]
    add     rsi, rax
    mov     rcx, 256 / 8
    rep     movsq

.uo_pk_adv:
    mov     eax, [rsp + 140]
    add     [rsp + 72], rax             ; stage_off += tile_bytes
    inc     dword [rsp + 132]
    jmp     .uo_si_lp
.uo_sg_nxt:
    inc     dword [rsp + 128]
    jmp     .uo_sg_lp
.uo_bi_nxt:
    inc     dword [rsp + 124]
    jmp     .uo_bi_lp
.uo_bg_nxt:
    inc     dword [rsp + 120]
    jmp     .uo_bg_lp

.uo_tile_flush:
    mov     rdx, [rsp + 72]
    test    rdx, rdx
    jz      .uo_ok
    sfence
    mov     rdi, [rsp + 64]
    mov     rsi, [rel st_stage_va]
    call    gpu_dma_copy

.uo_ok:
    xor     eax, eax
    jmp     .uo_ret
.uo_err:
    mov     rax, -1
.uo_ret:
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; PUBLIC: int64 st_vfp6_upload_tp2(uint32 n_ranks [edi])
;   n_ranks = 1 (single-GPU test/TP=1) or 2 (Dual V100 TP=2).
; ============================================================================
; i64 st_vfp6_estimate_vram_tp2(u32 n_ranks [edi], u64 *out_embd_bytes [rsi])
;   Dry-run pre-sum of per-GPU HBM2 slab bytes INCLUDING token_embd (no GPU alloc).
;   Writes token_embd byte size to *out_embd_bytes if non-NULL.
;   Returns total per-GPU slab bytes (>=0) or -1 on error.
; ============================================================================
st_vfp6_estimate_vram_tp2:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi                   ; n_ranks (1 or 2)
    mov     rbx, rsi                    ; out_embd_bytes
    test    rbx, rbx
    jz      .ev_chk_nr
    mov     qword [rbx], 0
.ev_chk_nr:
    cmp     r12d, 1
    jb      .ev_err
    cmp     r12d, 2
    ja      .ev_err

    mov     qword [rel st_sim_cur], 0
    mov     qword [rel st_sim_off], 0
    mov     qword [rel st_slab_cnt], 0

    xor     r13d, r13d
.ev_lay:
    cmp     r13d, 65
    jae     .ev_fin
    xor     r14d, r14d
    mov     r15d, 16
    cmp     r13d, 64
    jne     .ev_sl
    mov     r15d, 4
.ev_sl:
    cmp     r14d, r15d
    jae     .ev_lnxt
    cmp     r13d, 64
    jae     .ev_no_ab
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .ev_no_ab
    cmp     r14d, SL_GDN_ALPHA
    jne     .ev_no_ab
    mov     rdi, 491520
    cmp     r12d, 1
    jne     .ev_ab_ok
    mov     rdi, 983040
.ev_ab_ok:
    call    _st_presum_ensure_room
    test    rax, rax
    js      .ev_err
.ev_no_ab:
    mov     edi, r13d
    mov     esi, r14d
    mov     edx, r12d
    call    _st_slot_info
    test    rax, rax
    jz      .ev_snxt
    cmp     r13d, 64
    jne     .ev_add
    cmp     r14d, GL_EMBD
    jne     .ev_add
    test    rbx, rbx
    jz      .ev_add
    mov     [rbx], rax
.ev_add:
    mov     rdi, rax
    call    _st_presum_add
    test    rax, rax
    js      .ev_err
.ev_snxt:
    inc     r14d
    jmp     .ev_sl
.ev_lnxt:
    inc     r13d
    jmp     .ev_lay

.ev_fin:
    xor     rax, rax
    mov     rcx, [rel st_sim_cur]
    xor     edx, edx
    lea     r8, [rel st_slab_sz]
.ev_sum:
    cmp     rdx, rcx
    jae     .ev_tail
    add     rax, [r8 + rdx*8]
    inc     rdx
    jmp     .ev_sum
.ev_tail:
    mov     rdx, [rel st_sim_off]
    test    rdx, rdx
    jz      .ev_ret
    add     rdx, 65535
    and     rdx, -65536
    add     rax, rdx
    jmp     .ev_ret
.ev_err:
    mov     rax, -1
.ev_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
;   Pre-sizes exact HBM2 slabs, allocates per-GPU VRAM, interleaves & uploads
;   all parsed V100-FP6 / INT8-g64 / FP16 / FP32 / perm_to_vocab tensors.
;   Returns 0 on success, -1 on error.
; ============================================================================
st_vfp6_upload_tp2:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi                   ; n_ranks (1 or 2)
    cmp     r12d, 1
    jb      .up_err
    cmp     r12d, 2
    ja      .up_err

    ; Zero GPU weight tables & allocator state
    cld
    lea     rdi, [rel st_gpu_embd]
    xor     eax, eax
    mov     ecx, (4 * 2 * GSLOT_SIZE + 2 * 64 * GLAYER_STRIDE) / 8
    rep     stosq
    mov     qword [rel st_embd_host_va], 0
    mov     qword [rel st_sim_cur], 0
    mov     qword [rel st_sim_off], 0
    mov     qword [rel st_slab_cnt], 0
    mov     qword [rel st_slab_cur + 0], 0
    mov     qword [rel st_slab_cur + 8], 0
    mov     qword [rel st_slab_off + 0], 0
    mov     qword [rel st_slab_off + 8], 0
    mov     qword [rel st_slab_total + 0], 0
    mov     qword [rel st_slab_total + 8], 0

    ; Allocate shared 4 MiB H2D staging buffer (mapped on BOTH GPUs via nvrm.asm!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, ST_STAGE_BYTES
    mov     rsi, (ST_GPU_ALLOC_SYSMEM | ST_GPU_ALLOC_CPU | ST_GPU_ALLOC_LOW_VA | ST_GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .up_err
    mov     [rel st_stage_va], rax

    ; Pass 0: Exact dry-run pre-sum across layers (0..63) and globals (64)
    xor     r13d, r13d
.up_ps_lay:
    cmp     r13d, 65
    jae     .up_ps_fin
    xor     r14d, r14d
    mov     r15d, 16
    cmp     r13d, 64
    jne     .up_ps_sl
    mov     r15d, 4
.up_ps_sl:
    cmp     r14d, r15d
    jae     .up_ps_lnxt
    cmp     dword [rel g_embed_host], 0
    je      .up_ps_no_eh
    cmp     r13d, 64
    jne     .up_ps_no_eh
    cmp     r14d, GL_EMBD
    je      .up_ps_snxt
.up_ps_no_eh:
    cmp     r13d, 64
    jae     .up_ps_no_ab
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .up_ps_no_ab
    cmp     r14d, SL_GDN_ALPHA
    jne     .up_ps_no_ab
    mov     rdi, 491520
    cmp     r12d, 1
    jne     .up_ps_ab_ok
    mov     rdi, 983040
.up_ps_ab_ok:
    call    _st_presum_ensure_room
    test    rax, rax
    js      .up_err
.up_ps_no_ab:
    mov     edi, r13d
    mov     esi, r14d
    mov     edx, r12d
    call    _st_slot_info
    test    rax, rax
    jz      .up_ps_snxt
    mov     rdi, rax
    call    _st_presum_add
    test    rax, rax
    js      .up_err
.up_ps_snxt:
    inc     r14d
    jmp     .up_ps_sl
.up_ps_lnxt:
    inc     r13d
    jmp     .up_ps_lay

.up_ps_fin:
    mov     rax, [rel st_sim_cur]
    mov     rcx, [rel st_sim_off]
    test    rcx, rcx
    jnz     .up_tail_nz
    test    rax, rax
    jz      .up_ok
    mov     [rel st_slab_cnt], rax
    jmp     .up_alloc_ranks
.up_tail_nz:
    add     rcx, 65535
    and     rcx, -65536
    lea     r8, [rel st_slab_sz]
    mov     [r8 + rax*8], rcx
    inc     rax
    mov     [rel st_slab_cnt], rax

    ; Pass 1: Allocate exact HBM2 slabs on each rank and upload all slots!
.up_alloc_ranks:
    xor     ebx, ebx
.up_rk_lp:
    cmp     ebx, r12d
    jae     .up_ok
    mov     edi, ebx
    call    gpu_set_active

    xor     ebp, ebp
.up_sb_lp:
    cmp     rbp, [rel st_slab_cnt]
    jae     .up_rk_up
    lea     r8, [rel st_slab_sz]
    mov     rdi, [r8 + rbp*8]
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .up_err
    mov     rcx, rbx
    shl     rcx, 3
    add     rcx, rbp
    lea     r8, [rel st_slab_va]
    mov     [r8 + rcx*8], rax
    inc     rbp
    jmp     .up_sb_lp

.up_rk_up:
    xor     r13d, r13d
.up_u_lay:
    cmp     r13d, 65
    jae     .up_rk_nxt
    xor     r14d, r14d
    mov     r15d, 16
    cmp     r13d, 64
    jne     .up_u_sl
    mov     r15d, 4
.up_u_sl:
    cmp     r14d, r15d
    jae     .up_u_lnxt
    mov     edi, ebx
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, r12d
    call    _st_upload_one_slot
    test    rax, rax
    js      .up_err
    inc     r14d
    jmp     .up_u_sl
.up_u_lnxt:
    inc     r13d
    jmp     .up_u_lay

.up_rk_nxt:
    inc     ebx
    jmp     .up_rk_lp

.up_ok:
    ; Validate all mandatory global & 64-layer weight slots are present (never launch GPU kernels on va=0!)
    xor     ebx, ebx
.up_val_rk:
    cmp     ebx, r12d
    jae     .up_val_done
    mov     rax, rbx
    shl     rax, 4
    lea     rcx, [rel st_gpu_embd]
    cmp     qword [rcx + rax + GSLOT_VA], 0
    je      .up_err
    lea     rcx, [rel st_gpu_out_norm]
    cmp     qword [rcx + rax + GSLOT_VA], 0
    je      .up_err
    lea     rcx, [rel st_gpu_lmhead]
    cmp     qword [rcx + rax + GSLOT_VA], 0
    je      .up_err
    xor     r13d, r13d
.up_val_lay:
    cmp     r13d, 64
    jae     .up_val_rknxt
    mov     eax, ebx
    shl     eax, 6
    add     eax, r13d
    shl     rax, 8
    lea     rcx, [rel st_gpu_layers]
    add     rcx, rax
    mov     r15d, 14                    ; GDN: slots 0..13 mandatory
    mov     edx, r13d
    and     edx, 3
    cmp     edx, 3
    jne     .up_val_sl
    mov     r15d, 11                    ; Full-Attn: slots 0..10 mandatory
.up_val_sl:
    xor     r14d, r14d
.up_val_sllp:
    cmp     r14d, r15d
    jae     .up_val_chk_ab
    mov     rax, r14
    shl     rax, 4
    cmp     qword [rcx + rax + GSLOT_VA], 0
    je      .up_err
    inc     r14d
    jmp     .up_val_sllp
.up_val_chk_ab:
    mov     edx, r13d
    and     edx, 3
    cmp     edx, 3
    je      .up_val_lnxt
    mov     edx, [rcx + SL_GDN_ALPHA * GSLOT_SIZE + GSLOT_SB]
    shl     rdx, 1
    add     rdx, 255
    and     rdx, -256
    mov     rax, [rcx + SL_GDN_ALPHA * GSLOT_SIZE + GSLOT_VA]
    add     rax, rdx
    cmp     rax, [rcx + SL_GDN_BETA * GSLOT_SIZE + GSLOT_VA]
    jne     .up_err
.up_val_lnxt:
    inc     r13d
    jmp     .up_val_lay
.up_val_rknxt:
    inc     ebx
    jmp     .up_val_rk
.up_val_done:
    xor     eax, eax
    jmp     .up_ret
.up_err:
    mov     rax, -1
.up_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 6. Exact IEEE-754 F16 -> F32 Converter & HF 2D Row-Major -> SM70 RD32 Packer
; ============================================================================

; uint32 _st_f16_to_f32(uint16 h [edi]) -> eax (exact IEEE-754 binary32 bits)
_st_f16_to_f32:
    mov     eax, edi
    and     eax, 0x8000
    shl     eax, 16
    mov     ecx, edi
    shr     ecx, 10
    and     ecx, 31
    mov     edx, edi
    and     edx, 0x3FF
    test    ecx, ecx
    jz      .f16_zero_sub
    cmp     ecx, 31
    je      .f16_inf_nan
    add     ecx, 112
    shl     ecx, 23
    shl     edx, 13
    or      eax, ecx
    or      eax, edx
    ret
.f16_zero_sub:
    test    edx, edx
    jz      .f16_ret
    mov     ecx, 113
.f16_norm:
    test    edx, 0x400
    jnz     .f16_norm_done
    shl     edx, 1
    dec     ecx
    jmp     .f16_norm
.f16_norm_done:
    and     edx, 0x3FF
    shl     ecx, 23
    shl     edx, 13
    or      eax, ecx
    or      eax, edx
    ret
.f16_inf_nan:
    shl     edx, 13
    or      eax, 0x7F800000
    or      eax, edx
.f16_ret:
    ret

; Internal: Pack HF 2D row-major VFP6 triplet (is_i8=0) OR INT8 pair (is_i8=1)
;   into exact SM70 RD32 layout with fused in_proj_qkvz split & HF (16,3) V-head sharding!
; Args: rdi=rec_a, rsi=rec_b, rdx=rec_c, ecx=is_i8, r8=parent _st_upload_one_slot rsp
_st_pack_2d_rd32:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136                    ; 16-byte aligned before any call!
    ; [+0]  src_a, [+8] src_b, [+16] src_c
    ; [+24] stride_a, [+32] stride_b, [+40] stride_c
    ; [+48] cur_gpu_va, [+56] stage_off
    ; [+64] M_full, [+68] K_full, [+72] M_tiles_loc, [+76] n_sb_loc
    ; [+80] row_base, [+84] tile_bytes, [+88] is_i8, [+92] is_i8_signed
    ; [+96] shard_mode, [+100] rank, [+104] is_hf_vperm, [+108] dst_is_sysmem
    ; [+112] bm_loc, [+116] sb_loc, [+120] tile_row_base, [+124] n_sb_full
    ; [+128] dst_tile_ptr

    mov     rax, [rdi + TREC_DATA]
    mov     [rsp + 0], rax
    xor     eax, eax
    test    rsi, rsi
    jz      .p2d_nob
    mov     rax, [rsi + TREC_DATA]
.p2d_nob:
    mov     [rsp + 8], rax
    mov     rax, [rdx + TREC_DATA]
    mov     [rsp + 16], rax

    mov     [rsp + 88], ecx
    xor     eax, eax
    cmp     dword [rdi + TREC_DTYPE], ST_DT_I8
    sete    al
    mov     [rsp + 92], eax

    mov     eax, [rdi + TREC_FLAGS]
    and     eax, TFLAG_HF_VPERM
    mov     [rsp + 104], eax

    mov     eax, [r8 + 0]
    mov     [rsp + 100], eax
    mov     eax, [r8 + 40]
    mov     [rsp + 96], eax
    mov     rax, [r8 + 24]
    mov     [rsp + 48], rax
    mov     qword [rsp + 56], 0

    xor     eax, eax
    cmp     dword [rel g_embed_host], 0
    je      .p2d_sys_ok
    cmp     dword [r8 + 4], 64
    jne     .p2d_sys_ok
    cmp     dword [r8 + 8], GL_EMBD
    jne     .p2d_sys_ok
    mov     eax, 1
.p2d_sys_ok:
    mov     [rsp + 108], eax

    mov     r9d, [rdi + TREC_SHAPE + 0]
    mov     r10d, [rdi + TREC_SHAPE + 4]
    mov     dword [rsp + 80], 0
    test    ecx, ecx
    jnz     .p2d_dims_i8

    shl     r10d, 3
    mov     dword [rsp + 84], 6400
    cmp     r9d, 16384
    jne     .p2d_dims_set
    cmp     dword [r8 + 4], 64
    jae     .p2d_dims_set
    cmp     dword [r8 + 8], SL_GDN_QKV
    jne     .p2d_chk_gate
    mov     r9d, 10240
    jmp     .p2d_dims_set
.p2d_chk_gate:
    cmp     dword [r8 + 8], SL_GDN_GATE
    jne     .p2d_dims_set
    mov     dword [rsp + 80], 10240
    mov     r9d, 6144
    jmp     .p2d_dims_set

.p2d_dims_i8:
    mov     dword [rsp + 84], 8448
    cmp     r9d, 16384
    jne     .p2d_dims_set
    cmp     dword [r8 + 4], 64
    jae     .p2d_dims_set
    cmp     dword [r8 + 8], SL_GDN_QKV
    jne     .p2d_i8_chk_gate
    mov     r9d, 10240
    jmp     .p2d_dims_set
.p2d_i8_chk_gate:
    cmp     dword [r8 + 8], SL_GDN_GATE
    jne     .p2d_dims_set
    mov     dword [rsp + 80], 10240
    mov     r9d, 6144

.p2d_dims_set:
    mov     [rsp + 64], r9d
    mov     [rsp + 68], r10d
    mov     eax, r10d
    shr     eax, 8
    mov     [rsp + 124], eax

    mov     eax, r10d
    test    ecx, ecx
    jnz     .p2d_st_i8
    shr     eax, 1
    mov     [rsp + 24], rax
    shr     eax, 1
    mov     [rsp + 32], rax
    jmp     .p2d_st_sc
.p2d_st_i8:
    mov     [rsp + 24], rax
    mov     qword [rsp + 32], 0
.p2d_st_sc:
    mov     eax, r10d
    shr     eax, 5
    mov     [rsp + 40], rax

    mov     eax, r9d
    shr     eax, 5
    mov     edx, r10d
    shr     edx, 8
    mov     ebx, [rsp + 96]
    cmp     ebx, SH_FULL
    je      .p2d_loc_ok
    cmp     ebx, SH_COL_HALF
    je      .p2d_loc_col
    cmp     ebx, SH_COL_VPERM
    je      .p2d_loc_col
    shr     eax, 1
    jmp     .p2d_loc_ok
.p2d_loc_col:
    shr     edx, 1
.p2d_loc_ok:
    mov     [rsp + 72], eax
    mov     [rsp + 76], edx

    mov     dword [rsp + 112], 0
.p2d_bm_lp:
    mov     eax, [rsp + 112]
    cmp     eax, [rsp + 72]
    jae     .p2d_flush

    mov     ebx, [rsp + 96]
    cmp     ebx, SH_FULL
    je      .p2d_bm_mapped
    cmp     ebx, SH_COL_HALF
    je      .p2d_bm_mapped
    cmp     ebx, SH_COL_VPERM
    je      .p2d_bm_mapped
    cmp     ebx, SH_ROW_HALF
    je      .p2d_bm_rh
    cmp     ebx, SH_FRSPEC_EO
    je      .p2d_bm_eo
    cmp     ebx, SH_ROW_VPERM
    je      .p2d_bm_rvp
    cmp     ebx, SH_QKV_VPERM
    je      .p2d_bm_qkvp
.p2d_bm_rh:
    cmp     dword [rsp + 100], 0
    je      .p2d_bm_mapped
    add     eax, [rsp + 72]
    jmp     .p2d_bm_mapped
.p2d_bm_eo:
    shl     eax, 1
    add     eax, [rsp + 100]
    jmp     .p2d_bm_mapped
.p2d_bm_rvp:
    cmp     dword [rsp + 104], 0
    je      .p2d_bm_rvp_gguf
    mov     ecx, eax
    shr     ecx, 2
    and     eax, 3
    lea     r9, [rel st_hfv_lut]
    movzx   edx, byte [r9 + rcx]
    imul    ecx, dword [rsp + 100], 24
    add     edx, ecx
    shl     edx, 2
    add     eax, edx
    jmp     .p2d_bm_mapped
.p2d_bm_rvp_gguf:
    mov     eax, [rsp + 72]
    xor     edx, edx
    mov     r9d, 3
    div     r9d
    mov     r9d, eax
    mov     eax, [rsp + 112]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rsp + 100]
    imul    eax, r9d
    add     eax, edx
    jmp     .p2d_bm_mapped
.p2d_bm_qkvp:
    cmp     dword [rsp + 104], 0
    je      .p2d_bm_qkvp_gguf
    cmp     eax, 32
    jae     .p2d_bm_qkv_k
    mov     ecx, [rsp + 100]
    shl     ecx, 5
    add     eax, ecx
    jmp     .p2d_bm_mapped
.p2d_bm_qkv_k:
    cmp     eax, 64
    jae     .p2d_bm_qkv_v
    mov     ecx, [rsp + 100]
    shl     ecx, 5
    lea     eax, [eax + ecx + 32]
    jmp     .p2d_bm_mapped
.p2d_bm_qkv_v:
    sub     eax, 64
    mov     ecx, eax
    shr     ecx, 2
    and     eax, 3
    lea     r9, [rel st_hfv_lut]
    movzx   edx, byte [r9 + rcx]
    imul    ecx, dword [rsp + 100], 24
    add     edx, ecx
    shl     edx, 2
    lea     eax, [eax + edx + 128]
    jmp     .p2d_bm_mapped
.p2d_bm_qkvp_gguf:
    mov     eax, [rsp + 72]
    xor     edx, edx
    mov     r9d, 5
    div     r9d
    mov     r9d, eax
    mov     eax, [rsp + 112]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rsp + 100]
    imul    eax, r9d
    add     eax, edx

.p2d_bm_mapped:
    shl     eax, 5
    add     eax, [rsp + 80]
    mov     [rsp + 120], eax

    mov     dword [rsp + 116], 0
.p2d_sb_lp:
    mov     eax, [rsp + 116]
    cmp     eax, [rsp + 76]
    jae     .p2d_bm_nxt

    cmp     dword [rsp + 108], 0
    je      .p2d_stage_chk
    mov     rax, [rsp + 48]
    mov     [rsp + 128], rax
    jmp     .p2d_pack_tile

.p2d_stage_chk:
    mov     r10, [rsp + 56]
    mov     r11d, [rsp + 84]
    lea     rax, [r10 + r11]
    cmp     rax, ST_STAGE_BYTES
    jbe     .p2d_stage_ok
    sfence
    mov     rdi, [rsp + 48]
    mov     rsi, [rel st_stage_va]
    mov     rdx, r10
    call    gpu_dma_copy
    mov     r10, [rsp + 56]
    add     [rsp + 48], r10
    mov     qword [rsp + 56], 0
    xor     r10d, r10d
.p2d_stage_ok:
    mov     rax, [rel st_stage_va]
    add     rax, r10
    mov     [rsp + 128], rax

.p2d_pack_tile:
    cmp     dword [rsp + 88], 0
    jne     .p2d_do_i8

    ; --- Pack ONE VFP6 RD32 Tile (6,400 B) ---
    xor     r12d, r12d
.p2d_v_sub:
    cmp     r12d, 8
    jae     .p2d_v_sc
    mov     ebx, [rsp + 96]
    cmp     ebx, SH_COL_HALF
    je      .p2d_vs_ch
    cmp     ebx, SH_COL_VPERM
    je      .p2d_vs_cvp
    mov     r13d, [rsp + 116]
    shl     r13d, 3
    add     r13d, r12d
    jmp     .p2d_vs_ok
.p2d_vs_ch:
    mov     r13d, [rsp + 116]
    cmp     dword [rsp + 100], 0
    je      .p2d_vs_ch0
    add     r13d, [rsp + 76]
.p2d_vs_ch0:
    shl     r13d, 3
    add     r13d, r12d
    jmp     .p2d_vs_ok
.p2d_vs_cvp:
    cmp     dword [rsp + 104], 0
    je      .p2d_vs_cvp_gguf
    mov     ecx, [rsp + 116]
    shl     ecx, 1
    mov     edx, r12d
    shr     edx, 2
    add     ecx, edx
    lea     r9, [rel st_hfv_lut]
    movzx   r13d, byte [r9 + rcx]
    imul    ecx, dword [rsp + 100], 24
    add     r13d, ecx
    shl     r13d, 2
    mov     edx, r12d
    and     edx, 3
    add     r13d, edx
    jmp     .p2d_vs_ok
.p2d_vs_cvp_gguf:
    mov     eax, [rsp + 76]
    xor     edx, edx
    mov     r9d, 3
    div     r9d
    mov     r9d, eax
    mov     eax, [rsp + 116]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rsp + 100]
    imul    eax, r9d
    add     eax, edx
    shl     eax, 3
    lea     r13d, [eax + r12d]
.p2d_vs_ok:
    mov     r14, r13
    shl     r14, 4
    add     r14, [rsp + 0]
    mov     r15, r13
    shl     r15, 3
    add     r15, [rsp + 8]

    imul    eax, r12d, 768
    mov     rdi, [rsp + 128]
    add     rdi, rax                    ; dst_lo4 = tile + sub*768
    lea     rsi, [rdi + 512]            ; dst_hi2 = tile + sub*768 + 512
    mov     r8, [rsp + 24]
    mov     r9, [rsp + 32]
    mov     ebp, [rsp + 120]
    lea     r10, [rel st_wrow_lut]
    xor     ebx, ebx
.p2d_v_slot:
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
    jb      .p2d_v_slot
    inc     r12d
    jmp     .p2d_v_sub

.p2d_v_sc:
    mov     rdi, [rsp + 128]
    add     rdi, 6144
    jmp     .p2d_pack_scales

    ; --- Pack ONE INT8 g=64 RD32 Tile (8,448 B) ---
.p2d_do_i8:
    pxor    xmm7, xmm7
    cmp     dword [rsp + 92], 0
    je      .p2d_i8_nox
    movdqa  xmm7, [rel st_xor_i8]
.p2d_i8_nox:
    xor     r12d, r12d
.p2d_i_sub:
    cmp     r12d, 8
    jae     .p2d_i_sc
    mov     ebx, [rsp + 96]
    cmp     ebx, SH_COL_HALF
    je      .p2d_is_ch
    cmp     ebx, SH_COL_VPERM
    je      .p2d_is_cvp
    mov     r13d, [rsp + 116]
    shl     r13d, 3
    add     r13d, r12d
    jmp     .p2d_is_ok
.p2d_is_ch:
    mov     r13d, [rsp + 116]
    cmp     dword [rsp + 100], 0
    je      .p2d_is_ch0
    add     r13d, [rsp + 76]
.p2d_is_ch0:
    shl     r13d, 3
    add     r13d, r12d
    jmp     .p2d_is_ok
.p2d_is_cvp:
    cmp     dword [rsp + 104], 0
    je      .p2d_is_cvp_gguf
    mov     ecx, [rsp + 116]
    shl     ecx, 1
    mov     edx, r12d
    shr     edx, 2
    add     ecx, edx
    lea     r9, [rel st_hfv_lut]
    movzx   r13d, byte [r9 + rcx]
    imul    ecx, dword [rsp + 100], 24
    add     r13d, ecx
    shl     r13d, 2
    mov     edx, r12d
    and     edx, 3
    add     r13d, edx
    jmp     .p2d_is_ok
.p2d_is_cvp_gguf:
    mov     eax, [rsp + 76]
    xor     edx, edx
    mov     r9d, 3
    div     r9d
    mov     r9d, eax
    mov     eax, [rsp + 116]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rsp + 100]
    imul    eax, r9d
    add     eax, edx
    shl     eax, 3
    lea     r13d, [eax + r12d]
.p2d_is_ok:
    mov     r14, r13
    shl     r14, 5
    add     r14, [rsp + 0]

    mov     eax, r12d
    shl     eax, 10
    mov     rdi, [rsp + 128]
    add     rdi, rax
    mov     r8, [rsp + 24]
    mov     ebp, [rsp + 120]
    lea     r10, [rel st_wrow_lut]
    xor     ebx, ebx
.p2d_i_slot:
    movzx   eax, byte [r10 + rbx]
    add     eax, ebp
    imul    rax, r8
    movdqu  xmm0, [r14 + rax]
    movdqu  xmm1, [r14 + rax + 16]
    pxor    xmm0, xmm7
    pxor    xmm1, xmm7
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    add     rdi, 32
    inc     ebx
    cmp     ebx, 32
    jb      .p2d_i_slot
    inc     r12d
    jmp     .p2d_i_sub

.p2d_i_sc:
    mov     rdi, [rsp + 128]
    add     rdi, 8192

    ; --- Shared Scale Packer (4 groups x 32 slots x 2B = 256 B) ---
.p2d_pack_scales:
    mov     r8, [rsp + 40]
    mov     ebp, [rsp + 120]
    lea     r10, [rel st_wrow_lut]
    xor     r12d, r12d
.p2d_sc_grp:
    cmp     r12d, 4
    jae     .p2d_tile_done
    mov     ebx, [rsp + 96]
    cmp     ebx, SH_COL_HALF
    je      .p2d_sg_ch
    cmp     ebx, SH_COL_VPERM
    je      .p2d_sg_cvp
    mov     r13d, [rsp + 116]
    shl     r13d, 2
    add     r13d, r12d
    jmp     .p2d_sg_ok
.p2d_sg_ch:
    mov     r13d, [rsp + 116]
    cmp     dword [rsp + 100], 0
    je      .p2d_sg_ch0
    add     r13d, [rsp + 76]
.p2d_sg_ch0:
    shl     r13d, 2
    add     r13d, r12d
    jmp     .p2d_sg_ok
.p2d_sg_cvp:
    cmp     dword [rsp + 104], 0
    je      .p2d_sg_cvp_gguf
    mov     ecx, [rsp + 116]
    shl     ecx, 1
    mov     edx, r12d
    shr     edx, 1
    add     ecx, edx
    lea     r9, [rel st_hfv_lut]
    movzx   r13d, byte [r9 + rcx]
    imul    ecx, dword [rsp + 100], 24
    add     r13d, ecx
    shl     r13d, 1
    mov     edx, r12d
    and     edx, 1
    add     r13d, edx
    jmp     .p2d_sg_ok
.p2d_sg_cvp_gguf:
    mov     eax, [rsp + 76]
    xor     edx, edx
    mov     r9d, 3
    div     r9d
    mov     r9d, eax
    mov     eax, [rsp + 116]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rsp + 100]
    imul    eax, r9d
    add     eax, edx
    shl     eax, 2
    lea     r13d, [eax + r12d]
.p2d_sg_ok:
    mov     r14, r13
    shl     r14, 1
    add     r14, [rsp + 16]
    xor     ebx, ebx
.p2d_sc_slot:
    movzx   eax, byte [r10 + rbx]
    add     eax, ebp
    imul    rax, r8
    movzx   edx, word [r14 + rax]
    mov     [rdi + rbx*2], dx
    inc     ebx
    cmp     ebx, 32
    jb      .p2d_sc_slot
    add     rdi, 64
    inc     r12d
    jmp     .p2d_sc_grp

.p2d_tile_done:
    mov     eax, [rsp + 84]
    cmp     dword [rsp + 108], 0
    je      .p2d_adv_stage
    add     [rsp + 48], rax
    jmp     .p2d_sb_nxt
.p2d_adv_stage:
    add     [rsp + 56], rax
.p2d_sb_nxt:
    inc     dword [rsp + 116]
    jmp     .p2d_sb_lp
.p2d_bm_nxt:
    inc     dword [rsp + 112]
    jmp     .p2d_bm_lp

.p2d_flush:
    cmp     dword [rsp + 108], 0
    je      .p2d_flush_dma
    sfence
    jmp     .p2d_ret
.p2d_flush_dma:
    mov     rdx, [rsp + 56]
    test    rdx, rdx
    jz      .p2d_ret
    sfence
    mov     rdi, [rsp + 48]
    mov     rsi, [rel st_stage_va]
    call    gpu_dma_copy

.p2d_ret:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; st_parse_kv_v_center_file(path [rdi], out_r0 [rsi], out_r1 [rdx], out_hash [rcx])
;   Strictly validates an optional kv_v_center.safetensors sidecar:
;     - Regular file, 65546 <= size <= 16 MiB
;     - Bounded JSON header (2 <= hdr_len <= 1 MiB), trailing whitespace only
;     - Single required tensor key "kv_v_center" (plus optional "__metadata__")
;     - Exact dtype == "F32", shape == [16, 4, 256], data_offsets == [0, 65536]
;     - Exact payload size == 65,536 B, all 16,384 float32 values finite (no NaN/Inf)
;   On success: writes 32 KiB (kv_h [0,1]) to out_r0, 32 KiB (kv_h [2,3]) to out_r1,
;   writes non-zero 64-bit FNV-1a payload hash to *out_hash (if non-NULL), returns 0.
;   Returns -2 on ENOENT (missing file), -1 on any validation/IO error (atomic: no partial writes).
; ============================================================================
_kvc_u64:
    call    _json_ws
    cmp     rbx, r15
    jae     .ku_err
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .ku_err
    xor     eax, eax
.ku_lp:
    cmp     rbx, r15
    jae     .ku_ok
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .ku_ok
    cmp     rax, 1048576
    ja      .ku_err
    imul    rax, rax, 10
    add     rax, rcx
    inc     rbx
    jmp     .ku_lp
.ku_ok:
    cmp     rax, 1048576
    ja      .ku_err
    xor     edx, edx
    ret
.ku_err:
    mov     rdx, -1
    ret

st_parse_kv_v_center_file:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; [rsp+0]=out_r0, [rsp+8]=out_r1, [rsp+16]=out_hash, [rsp+24]=base, [rsp+32]=file_sz,
    ; [rsp+40]=data_ptr, [rsp+48]=fd, [rsp+52]=found, [rsp+56]=fmask,
    ; [rsp+64]=key_buf[64], [rsp+128]=val_buf[32], [rsp+160]=stat_buf[144]
    sub     rsp, 312

    mov     [rsp + 0], rsi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx
    mov     dword [rsp + 48], -1
    mov     qword [rsp + 24], 0
    mov     dword [rsp + 52], 0
    mov     dword [rsp + 56], 0

    test    rdi, rdi
    jz      .kvc_err
    cmp     byte [rdi], 0
    je      .kvc_err
    test    rsi, rsi
    jz      .kvc_err
    test    rdx, rdx
    jz      .kvc_err

    call    _st_open_ro
    cmp     rax, -2                     ; -ENOENT
    je      .kvc_enoent
    test    rax, rax
    js      .kvc_err
    mov     [rsp + 48], eax

    mov     edi, eax
    lea     rsi, [rsp + 160]
    mov     eax, ST_SYS_fstat
    syscall
    test    rax, rax
    js      .kvc_close_err

    mov     eax, [rsp + 160 + 24]       ; st_mode
    and     eax, 0xF000
    cmp     eax, 0x8000                 ; S_IFREG
    jne     .kvc_close_err

    mov     rsi, [rsp + 160 + ST_STAT_ST_SIZE]
    cmp     rsi, (8 + 2 + 65536)
    jb      .kvc_close_err
    cmp     rsi, 0x1000000              ; 16 MiB cap
    ja      .kvc_close_err
    mov     [rsp + 32], rsi

    xor     edi, edi
    mov     edx, ST_PROT_READ
    mov     r10d, ST_MAP_PRIVATE
    mov     r8d, [rsp + 48]
    xor     r9d, r9d
    mov     eax, ST_SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .kvc_close_err
    mov     [rsp + 24], rax

    ; Validate 8-byte LE header length and exact 65,536 B payload
    mov     rcx, [rax]
    cmp     rcx, 2
    jb      .kvc_unmap_err
    cmp     rcx, 0x100000               ; 1 MiB header cap
    ja      .kvc_unmap_err
    mov     rdx, [rsp + 32]
    sub     rdx, 8
    cmp     rcx, rdx
    ja      .kvc_unmap_err
    sub     rdx, rcx
    cmp     rdx, 65536
    jne     .kvc_unmap_err

    lea     rbx, [rax + 8]              ; JSON header start
    lea     r15, [rbx + rcx]            ; JSON header end == data_ptr
    mov     [rsp + 40], r15

    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], '{'
    jne     .kvc_unmap_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], '}'
    je      .kvc_unmap_err              ; empty header has no "kv_v_center"

.kvc_top_lp:
    lea     rdi, [rsp + 64]
    mov     esi, 64
    call    _json_str
    test    rax, rax
    js      .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], ':'
    jne     .kvc_unmap_err
    inc     rbx

    lea     rdi, [rsp + 64]
    lea     rsi, [rel s_metadata]
    call    _st_streq
    test    eax, eax
    jz      .kvc_chk_tkey
    call    _json_skip_val
    test    rax, rax
    js      .kvc_unmap_err
    jmp     .kvc_top_sep

.kvc_chk_tkey:
    lea     rdi, [rsp + 64]
    lea     rsi, [rel s_k_vcenter]
    call    _st_streq
    test    eax, eax
    jz      .kvc_unmap_err              ; reject unexpected extra/wrong tensor key
    cmp     dword [rsp + 52], 0
    jne     .kvc_unmap_err              ; reject duplicate "kv_v_center"
    mov     dword [rsp + 52], 1

    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], '{'
    jne     .kvc_unmap_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], '}'
    je      .kvc_unmap_err

.kvc_fld_lp:
    lea     rdi, [rsp + 128]
    mov     esi, 32
    call    _json_str
    test    rax, rax
    js      .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], ':'
    jne     .kvc_unmap_err
    inc     rbx

    ; "dtype": "F32"
    lea     rdi, [rsp + 128]
    lea     rsi, [rel s_k_dtype]
    call    _st_streq
    test    eax, eax
    jz      .kvc_fld_shape
    test    dword [rsp + 56], 1
    jnz     .kvc_unmap_err
    lea     rdi, [rsp + 128]
    mov     esi, 32
    call    _json_str
    test    rax, rax
    js      .kvc_unmap_err
    lea     rdi, [rsp + 128]
    lea     rsi, [rel s_dt_f32]
    call    _st_streq
    test    eax, eax
    jz      .kvc_unmap_err
    or      dword [rsp + 56], 1
    jmp     .kvc_fld_sep

.kvc_fld_shape:
    ; "shape": [16, 4, 256]
    lea     rdi, [rsp + 128]
    lea     rsi, [rel s_k_shape]
    call    _st_streq
    test    eax, eax
    jz      .kvc_fld_offs
    test    dword [rsp + 56], 2
    jnz     .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], '['
    jne     .kvc_unmap_err
    inc     rbx
    call    _kvc_u64
    test    rdx, rdx
    js      .kvc_unmap_err
    cmp     rax, 16
    jne     .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], ','
    jne     .kvc_unmap_err
    inc     rbx
    call    _kvc_u64
    test    rdx, rdx
    js      .kvc_unmap_err
    cmp     rax, 4
    jne     .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], ','
    jne     .kvc_unmap_err
    inc     rbx
    call    _kvc_u64
    test    rdx, rdx
    js      .kvc_unmap_err
    cmp     rax, 256
    jne     .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], ']'
    jne     .kvc_unmap_err
    inc     rbx
    or      dword [rsp + 56], 2
    jmp     .kvc_fld_sep

.kvc_fld_offs:
    ; "data_offsets": [0, 65536]
    lea     rdi, [rsp + 128]
    lea     rsi, [rel s_k_offsets]
    call    _st_streq
    test    eax, eax
    jz      .kvc_fld_skip
    test    dword [rsp + 56], 4
    jnz     .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], '['
    jne     .kvc_unmap_err
    inc     rbx
    call    _kvc_u64
    test    rdx, rdx
    js      .kvc_unmap_err
    test    rax, rax
    jnz     .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], ','
    jne     .kvc_unmap_err
    inc     rbx
    call    _kvc_u64
    test    rdx, rdx
    js      .kvc_unmap_err
    cmp     rax, 65536
    jne     .kvc_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    cmp     byte [rbx], ']'
    jne     .kvc_unmap_err
    inc     rbx
    or      dword [rsp + 56], 4
    jmp     .kvc_fld_sep

.kvc_fld_skip:
    call    _json_skip_val
    test    rax, rax
    js      .kvc_unmap_err

.kvc_fld_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .kvc_fld_nxt
    cmp     al, '}'
    jne     .kvc_unmap_err
    inc     rbx
    cmp     dword [rsp + 56], 7
    jne     .kvc_unmap_err
    jmp     .kvc_top_sep
.kvc_fld_nxt:
    inc     rbx
    jmp     .kvc_fld_lp

.kvc_top_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .kvc_unmap_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .kvc_top_nxt
    cmp     al, '}'
    jne     .kvc_unmap_err
    inc     rbx
    jmp     .kvc_top_done
.kvc_top_nxt:
    inc     rbx
    jmp     .kvc_top_lp

.kvc_top_done:
    call    _json_ws
    cmp     rbx, r15
    jne     .kvc_unmap_err              ; reject trailing non-whitespace bytes
    cmp     dword [rsp + 52], 1
    jne     .kvc_unmap_err

    ; Reject any NaN or Inf across all 16,384 float32 values
    mov     rsi, [rsp + 40]
    xor     ecx, ecx
.kvc_fin_lp:
    mov     eax, [rsi + rcx*4]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    je      .kvc_unmap_err
    inc     ecx
    cmp     ecx, 16384
    jb      .kvc_fin_lp

    ; 64-bit FNV-1a payload hash XOR domain tag ("VCENTER1"), guaranteed non-zero
    mov     rax, 0xcbf29ce484222325
    mov     r8,  0x00000100000001b3
    xor     ecx, ecx
.kvc_hash_lp:
    movzx   edx, byte [rsi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     ecx
    cmp     ecx, 65536
    jb      .kvc_hash_lp
    mov     rdx, 0x5643454E54455231     ; "VCENTER1"
    xor     rax, rdx
    mov     rdx, 1
    test    rax, rax
    cmovz   rax, rdx
    mov     rcx, [rsp + 16]
    test    rcx, rcx
    jz      .kvc_slice
    mov     [rcx], rax

.kvc_slice:
    ; Slice [16, 4, 256] F32 -> out_r0[16, 2, 256] (kv_h 0..1) + out_r1[16, 2, 256] (kv_h 2..3)
    cld
    mov     r12, [rsp + 40]
    mov     r13, [rsp + 0]
    mov     r14, [rsp + 8]
    xor     ebp, ebp
.kvc_sl_lp:
    mov     rsi, r12
    mov     rdi, r13
    mov     ecx, 256                    ; 256 qwords = 2048 B = [2, 256] F32
    rep     movsq
    mov     rdi, r14
    mov     ecx, 256
    rep     movsq
    add     r12, 4096
    add     r13, 2048
    add     r14, 2048
    inc     ebp
    cmp     ebp, 16
    jb      .kvc_sl_lp

    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
    mov     eax, ST_SYS_munmap
    syscall
    mov     edi, [rsp + 48]
    mov     eax, ST_SYS_close
    syscall
    xor     eax, eax
    jmp     .kvc_ret

.kvc_unmap_err:
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
    mov     eax, ST_SYS_munmap
    syscall
.kvc_close_err:
    mov     edi, [rsp + 48]
    mov     eax, ST_SYS_close
    syscall
.kvc_err:
    mov     rax, -1
    jmp     .kvc_ret
.kvc_enoent:
    mov     rax, -2
.kvc_ret:
    add     rsp, 312
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
