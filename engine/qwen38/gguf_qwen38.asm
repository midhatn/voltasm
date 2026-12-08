; ============================================================================
; gguf_qwen38.asm - Pure x86-64 NASM GGUF v3 Parser + Exact TP=2 Sharded
;                   HBM2 Weight Uploader for Qwen3.8-27B Dense Hybrid
;
; Zero libc. Zero libcuda.so. Zero host re-quantization!
; Reads unmodified GGUF blocks (Q5_K, Q4_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL, F32)
; and streams them into exact pre-summed <=3.5 GiB HBM2 slabs per V100 via VOLTA_DMA_COPY_A!
;
; Exact GDN V-Head TP=2 Mapping (verified vs llama.cpp & sm86/qwen35-moe):
;   Hk=16, Hv=48, kh = vh % 16!
;   GPU 0 (rank 0): Q/K heads 0..7,  V heads [0..7, 16..23, 32..39] (groups 0,2,4)
;   GPU 1 (rank 1): Q/K heads 8..15, V heads [8..15, 24..31, 40..47] (groups 1,3,5)
;   Local on each GPU: Hk_local = 8, Hv_local = 24, kh_local = vh_local & 7!
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef TRACKAB_STAGE
%define TRACKAB_STAGE 4         ; 0=TrackB+C+Q11, 1=L0_ffn_up, 2=+DP(155), 3=+HSK/SK(216), 4=+DualFFN(325)+1MiB_WF16
%endif

extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_munmap, sys_close, sys_fadvise64_dontneed
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gg_tokenizer_init
extern gpu_set_active, gpu_alloc, gpu_dma_copy
extern q38_get_act_va, q38_predeq_tensor, q38_repack_tensor, q38_repack_lmhead_planar
extern g_decode_raw, g_decode_compact, g_embed_host
extern g_peer_enabled:weak, g_ssj_enabled:weak, g_spec_sass_enabled:weak

; Exports required by ../dense/tokenizer_gguf.asm and qwen38_engine.asm
global g_ctx
global gg_tokens, gg_merges, gg_types, gg_bos, gg_add_bos, gg_arch
global q38_gguf_load
global q38_upload_weights
global q38_gguf_estimate_vram_tp2
global q38_gpu_layers, q38_gpu_embd, q38_gpu_out_norm, q38_gpu_lmhead

; Quant type IDs (GGML)
%define QT_F32      0
%define QT_F16      1
%define QT_Q8_0     8
%define QT_Q4_K     12
%define QT_Q5_K     13
%define QT_Q6_K     14
%define QT_IQ4_NL     20
%define QT_IQ4_XS     23
%define QT_IQ4XS_CP         102                 ; Q22a CP4 repack tag: raw IQ4_XS -> IQ4_CP4 (144 B/SB)
%define QT_IQ4_CP           103                 ; Q22a Unified Compact-Planar IQ4_CP4 (144 B/SB = 576 B/4-row SB)
%define QT_Q4K_CP           104                 ; Q21 Compact-Planar Q4_K (160 B/SB = 0.625 B/wt)
%define QT_Q5K_CP           105                 ; Q21 Compact-Planar Q5_K (192 B/SB = 0.750 B/wt)
%define QT_Q6K_CP           106                 ; Q21 Compact-Planar Q6_K (224 B/SB = 0.875 B/wt)
%define QT_Q8_0_CP          107                 ; Q22d+ RD32 Q8_0 (272 B/SB = 1088 B/sub, 0 extra VRAM!)
%define QT_Q5K_SOA16       116  ; P1-1 SOA16 repacked Q5_K (2048 B / 64x32 sub-tile)
%define QT_Q6K_SOA16       117  ; P1-1 SOA16 repacked Q6_K (2048 B / 64x32 sub-tile)
%define QT_Q5K_Q6FMT_SOA16 118  ; P1-1 SOA16 Q5_K in Q6 5+5+5+1 layout

; Layer tensor slot indices (0..15)
%define SL_ATTN_NORM    0
%define SL_POST_NORM    1
%define SL_FFN_GATE     2
%define SL_FFN_UP       3
%define SL_FFN_DOWN     4
; GDN slots (l % 4 != 3)
%define SL_GDN_QKV      5
%define SL_GDN_GATE     6
%define SL_GDN_OUT      7
%define SL_GDN_ALPHA    8
%define SL_GDN_BETA     9
%define SL_GDN_CONV     10
%define SL_GDN_A        11
%define SL_GDN_DT       12
%define SL_GDN_NORM     13
; Full Attn slots (l % 4 == 3)
%define SL_ATT_Q        5
%define SL_ATT_K        6
%define SL_ATT_V        7
%define SL_ATT_O        8
%define SL_ATT_QNORM    9
%define SL_ATT_KNORM    10

; Sharding modes
%define SH_FULL         0
%define SH_ROW_HALF     1
%define SH_COL_HALF     2
%define SH_ROW_VPERM    3
%define SH_COL_VPERM    4
%define SH_QKV_VPERM    5
%define SH_CONV_QKV_VPERM_T 6           ; C3: QKV_VPERM shard [5120,4] f32 -> transposed [4,5120] f32!
%define SH_PREDEQ       0x100           ; Q11: GEMM slot eligible for load-time FP16 pre-dequant
%define SH_TAB_DP       0x200           ; Track AxB Q14b (Stage 2): DP 128x256_8w (M==5120)
%define SH_TAB_HSK      0x400           ; Track AxB Q14c (Stage 3): HSK 128x256_8w & att_k/v SK
%define SH_TAB_DUAL     0x800           ; Track AxB Q14d (Stage 4): Dual-GEMM 128x128_8w SwiGLU
%define SH_P1_SOA16     0x1000          ; P1-1: Repack slot to SOA16 (2048 B / 64x32 sub-tile)

; GPU alloc flags (from nvrm.asm)
%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_CACHED    32
%define GPU_ALLOC_PEER      64

%define STAGE_BYTES         (16 << 20)
%define SLAB_MAX_BYTES      0xE0000000      ; Q11: 3.5 GiB max per slab (exact tail rounded to 2 MiB!)
%define MAX_SLABS           8               ; Q11: 8 slabs max (rank << 3 in g_slab_va!)
%define ACT_STAGE_MAX       0x4D00000       ; 77 MiB G_ACT_VA raw staging ceiling

; Host tensor descriptor: 32 bytes
;   +0  u64 data_ptr  (host mmap pointer to raw tensor data)
;   +8  u32 qtype
;   +12 u32 row_bytes (bytes per row in GGUF)
;   +16 u32 n_rows    (rows in GGUF: ne1, or 1 for 1D)
;   +20 u32 ne0       (cols in GGUF: ne0)
;   +24 u64 reserved
%define HDESC_DATA      0
%define HDESC_QTYPE     8
%define HDESC_ROWB      12
%define HDESC_NROWS     16
%define HDESC_NE0       20
%define HDESC_SIZE      32

; GPU weight slot: 16 bytes
;   +0  u64 gpu_va
;   +8  u32 qtype
;   +12 u32 total_sb  (local superblocks of 256, or bytes for F32)
%define GSLOT_VA        0
%define GSLOT_QTYPE     8
%define GSLOT_SB        12
%define GSLOT_SIZE      16
%define GLAYER_STRIDE   (16 * GSLOT_SIZE)   ; 256 bytes/layer

section .rodata
k_tok_tokens:   db "tokenizer.ggml.tokens", 0
k_tok_merges:   db "tokenizer.ggml.merges", 0
k_tok_types:    db "tokenizer.ggml.token_type", 0
k_tok_bos:      db "tokenizer.ggml.bos_token_id", 0
k_tok_eos:      db "tokenizer.ggml.eos_token_id", 0
k_align:        db "general.alignment", 0

s_token_embd:   db "token_embd.weight", 0
s_output_norm:  db "output_norm.weight", 0
s_output_wt:    db "output.weight", 0

; Suffixes after "blk.<L>."
s_attn_norm:    db "attn_norm.weight", 0
s_post_norm:    db "post_attention_norm.weight", 0
s_ffn_gate:     db "ffn_gate.weight", 0
s_ffn_up:       db "ffn_up.weight", 0
s_ffn_down:     db "ffn_down.weight", 0
s_attn_qkv:     db "attn_qkv.weight", 0
s_attn_gate:    db "attn_gate.weight", 0
s_ssm_out:      db "ssm_out.weight", 0
s_ssm_alpha:    db "ssm_alpha.weight", 0
s_ssm_beta:     db "ssm_beta.weight", 0
s_ssm_conv:     db "ssm_conv1d.weight", 0
s_ssm_a:        db "ssm_a", 0
s_ssm_dt:       db "ssm_dt.bias", 0
s_ssm_norm:     db "ssm_norm.weight", 0
s_attn_q:       db "attn_q.weight", 0
s_attn_k:       db "attn_k.weight", 0
s_attn_v:       db "attn_v.weight", 0
s_attn_out:     db "attn_output.weight", 0
s_attn_qnorm:   db "attn_q_norm.weight", 0
s_attn_knorm:   db "attn_k_norm.weight", 0

msg_gguf_err:   db "[ERR] GGUF parse/open failed!", 10, 0
msg_gguf_ok:    db "[OK] GGUF parsed (Qwen3.8-27B 64 active layers + tokenizer ready)", 10, 0
msg_up_done:    db "[OK] TP=2 weights uploaded to Dual V100 HBM2 (data MB/GPU=", 0
msg_up_alloc:   db ", slabs=", 0
msg_up_alloc2:  db " alloc MB/GPU=", 0
msg_up_predeq:  db ", pre-dequant FP16=", 0
msg_up_repack:  db ", repacked 4K=", 0
msg_up_end:     db ")", 10, 0
msg_up_err:     db "[ERR] Weight upload / pre-dequant failed!", 10, 0

; Table of superblock-256 byte sizes indexed by qtype (0..24)
align 4
sb256_bytes:
    dd 1024, 512, 0, 0, 0, 0, 0, 0          ; 0=F32, 1=F16
    dd 272,  0,   0, 0, 144, 176, 210, 0    ; 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K
    dd 0,    0,   0, 0, 144, 0,   0,   136  ; 20=IQ4_NL, 23=IQ4_XS
    dd 0

section .bss
alignb 64
g_ctx:          resb 1024
gg_tokens:      resq 1
gg_merges:      resq 1
gg_types:       resq 1
gg_bos:         resq 1
gg_add_bos:     resq 1
gg_arch:        resq 1

g_mmap_base:    resq 1
g_mmap_size:    resq 1
g_data_base:    resq 1
g_alignment:    resq 1
g_gguf_fd_p1:   resd 1                          ; fd + 1 (0 = closed; keeps fd until post-upload fadvise64)
g_stat_buf:     resb 160

; Host parsed descriptors
alignb 32
h_embd:         resb HDESC_SIZE
h_out_norm:     resb HDESC_SIZE
h_lmhead:       resb HDESC_SIZE
h_layers:       resb (64 * 16 * HDESC_SIZE)     ; 32 KB

; GPU weight tables (2 ranks x 64 layers x 16 slots x 16B = 32 KB)
alignb 32
q38_gpu_embd:       resb (2 * GSLOT_SIZE)
q38_gpu_out_norm:   resb (2 * GSLOT_SIZE)
q38_gpu_lmhead:     resb (2 * GSLOT_SIZE)
q38_gpu_layers:     resb (2 * 64 * GLAYER_STRIDE)

; Per-GPU slab bump allocator state (indexed by (rank << 3) + slab_idx for MAX_SLABS=8!)
g_slab_va:      resq (2 * MAX_SLABS)
g_slab_sz:      resq MAX_SLABS      ; Q11: exact pre-summed slab byte sizes (2 MiB aligned, <= 3.5 GiB)
g_slab_count:   resq 1              ; Q11: exact number of slabs per GPU
g_slab_alloc_b: resq 1              ; Q11: total allocated slab VRAM bytes per GPU
g_slab_cur:     resq 2              ; current slab index (0..MAX_SLABS-1)
g_slab_off:     resq 2              ; offset inside current slab
g_slab_total:   resq 2              ; total bytes uploaded to GPU r
g_predeq_cnt:   resq 1              ; Q11: pre-dequanted FP16 tensor count on GPU 0
g_repack_cnt:   resq 1              ; Track AxB: 4K-repacked tensor count on GPU 0
g_sim_cur:      resq 1              ; dry-run slab index
g_sim_off:      resq 1              ; dry-run slab offset
g_stage_va:     resq 1              ; shared 16 MiB sysmem staging buffer

section .text

; ----------------------------------------------------------------------------
; Helper: match_len_cstr(ptr=rsi, len=rcx, cstr=rdi) -> rax=1 if equal else 0
; ----------------------------------------------------------------------------
match_len_cstr:
    push    rsi
    push    rdi
    push    rcx
    push    rdx
    xor     eax, eax
.ml:
    test    rcx, rcx
    jz      .chk_end
    mov     dl, [rdi]
    test    dl, dl
    jz      .ret0
    cmp     dl, [rsi]
    jne     .ret0
    inc     rsi
    inc     rdi
    dec     rcx
    jmp     .ml
.chk_end:
    cmp     byte [rdi], 0
    jne     .ret0
    mov     eax, 1
.ret0:
    pop     rdx
    pop     rcx
    pop     rdi
    pop     rsi
    ret

; ----------------------------------------------------------------------------
; Helper: skip_gguf_val(ptr=rbx, vtype=eax) -> rbx advanced past value
; ----------------------------------------------------------------------------
skip_gguf_val:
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
    mov     r12d, [rbx]                 ; elem_type
    mov     r13, [rbx + 4]              ; count
    add     rbx, 12
    ; Fast-path fixed-width element arrays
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
    jz      .adone
    mov     eax, r12d
    call    skip_gguf_val
    dec     r13
    jmp     .alp
.a1: add rbx, r13
    jmp .adone
.a2: lea rbx, [rbx + r13*2]
    jmp .adone
.a4: lea rbx, [rbx + r13*4]
    jmp .adone
.a8: lea rbx, [rbx + r13*8]
.adone:
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; q38_gguf_load(rdi = path_cstr) -> rax = 0 on success, <0 on error
; ----------------------------------------------------------------------------
q38_gguf_load:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    ; Defaults
    mov     qword [rel g_alignment], 32
    mov     qword [rel gg_arch], 2              ; Qwen architecture
    mov     qword [rel gg_add_bos], 0
    mov     qword [rel gg_bos], 248044
    lea     rax, [rel g_ctx]
    mov     qword [rax + CTX_VOCAB_SIZE], 248320
    mov     qword [rax + CTX_EOS_1], 248046
    mov     qword [rax + CTX_EOS_2], 248044

    ; Close any previously retained GGUF fd before opening a new file
    mov     eax, [rel g_gguf_fd_p1]
    test    eax, eax
    jz      .open_new
    push    rdi
    mov     dword [rel g_gguf_fd_p1], 0
    lea     edi, [eax - 1]
    call    sys_close
    pop     rdi
.open_new:
    ; Open & fstat & mmap file
    call    sys_openat_ro
    test    rax, rax
    js      .fail
    mov     r12, rax                            ; fd

    mov     rdi, r12
    lea     rsi, [rel g_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .fail_close
    mov     r13, [rel g_stat_buf + 48]          ; st_size
    mov     [rel g_mmap_size], r13

    mov     rdi, r13                            ; size
    mov     rsi, r12                            ; fd
    call    sys_mmap_file
    cmp     rax, -4096
    ja      .fail_close
    mov     [rel g_mmap_base], rax
    mov     rbx, rax

    ; Retain fd (+1) until q38_upload_weights finishes so we can fadvise64(DONTNEED)
    lea     eax, [r12 + 1]
    mov     [rel g_gguf_fd_p1], eax

    ; Verify GGUF magic ("GGUF" = 0x46554747)
    cmp     dword [rbx], 0x46554747
    jne     .fail
    mov     r14, [rbx + 8]                      ; n_tensors
    mov     r15, [rbx + 16]                     ; n_kv
    add     rbx, 24

    ; --- 1. Parse KV section ---
.kv_lp:
    test    r15, r15
    jz      .kv_done
    mov     rcx, [rbx]                          ; key_len
    lea     rsi, [rbx + 8]                      ; key_ptr
    lea     rbx, [rbx + rcx + 8]
    mov     ebp, [rbx]                          ; vtype
    add     rbx, 4

    ; Check keys we need
    lea     rdi, [rel k_tok_tokens]
    call    match_len_cstr
    test    eax, eax
    jz      .not_tokens
    lea     rax, [rbx + 4]                      ; point to u64 count!
    mov     [rel gg_tokens], rax
    jmp     .kv_skip
.not_tokens:
    lea     rdi, [rel k_tok_merges]
    call    match_len_cstr
    test    eax, eax
    jz      .not_merges
    lea     rax, [rbx + 4]
    mov     [rel gg_merges], rax
    jmp     .kv_skip
.not_merges:
    lea     rdi, [rel k_tok_types]
    call    match_len_cstr
    test    eax, eax
    jz      .not_types
    lea     rax, [rbx + 4]
    mov     [rel gg_types], rax
    jmp     .kv_skip
.not_types:
    lea     rdi, [rel k_tok_bos]
    call    match_len_cstr
    test    eax, eax
    jz      .not_bos
    mov     eax, [rbx]
    mov     [rel gg_bos], rax
    jmp     .kv_skip
.not_bos:
    lea     rdi, [rel k_tok_eos]
    call    match_len_cstr
    test    eax, eax
    jz      .not_eos
    mov     eax, [rbx]
    lea     rdx, [rel g_ctx]
    mov     [rdx + CTX_EOS_1], rax
    jmp     .kv_skip
.not_eos:
    lea     rdi, [rel k_align]
    call    match_len_cstr
    test    eax, eax
    jz      .kv_skip
    mov     eax, [rbx]
    mov     [rel g_alignment], rax

.kv_skip:
    mov     eax, ebp
    call    skip_gguf_val
    dec     r15
    jmp     .kv_lp

.kv_done:
    ; Save start of tensor table (r12) so we can find data_base first, then resolve pointers!
    mov     r12, rbx
    mov     r15, r14
.scan_t:
    test    r15, r15
    jz      .scan_done
    mov     rcx, [rbx]
    lea     rbx, [rbx + rcx + 8]
    mov     eax, [rbx]                          ; n_dims
    lea     rbx, [rbx + 4 + rax*8 + 12]         ; dims + qtype(4) + off(8)
    dec     r15
    jmp     .scan_t
.scan_done:
    ; data_base = align_up(rbx - mmap_base, g_alignment) + mmap_base
    mov     rax, rbx
    sub     rax, [rel g_mmap_base]
    mov     rcx, [rel g_alignment]
    dec     rcx
    add     rax, rcx
    not     rcx
    and     rax, rcx
    add     rax, [rel g_mmap_base]
    mov     [rel g_data_base], rax

    ; --- 2. Parse Tensor Table (r12 = start, r14 = n_tensors) ---
    mov     rbx, r12
    mov     r15, r14
.t_lp:
    test    r15, r15
    jz      .t_done

    mov     rcx, [rbx]                          ; name_len
    lea     rsi, [rbx + 8]                      ; name_ptr
    lea     r8,  [rbx + rcx + 8]                ; -> n_dims
    mov     r9d, [r8]                           ; n_dims
    mov     r10, [r8 + 4]                       ; ne0
    mov     r11, 1                              ; ne1 (default 1 for 1D)
    cmp     r9d, 2
    jb      .got_dims
    mov     r11, [r8 + 12]                      ; ne1 = n_rows
.got_dims:
    lea     rax, [r8 + 4 + r9*8]
    mov     ebp, [rax]                          ; qtype
    mov     rdx, [rax + 4]                      ; rel_off
    add     rdx, [rel g_data_base]              ; abs host data_ptr
    lea     rbx, [rax + 12]                     ; next tensor entry!

    ; Compute row_bytes into r8d:
    ;   if qtype == F32 (0): ne0 * 4
    ;   else: (ne0 / 256) * sb256_bytes[qtype]  (all 2D quantized tensors have ne0%256==0!)
    cmp     ebp, QT_F32
    jne     .calc_qrow
    mov     r8, r10
    shl     r8, 2
    jmp     .rowb_ok
.calc_qrow:
    lea     rax, [rel sb256_bytes]
    mov     r8d, [rax + rbp*4]
    mov     rax, r10
    shr     rax, 8
    imul    r8, rax
.rowb_ok:

    ; Match tensor name -> target HDESC pointer in rdi (or 0 to ignore)
    ; Check global tensors first
    lea     rdi, [rel s_token_embd]
    call    match_len_cstr
    test    eax, eax
    jz      .chk_onorm
    lea     rdi, [rel h_embd]
    jmp     .store_desc
.chk_onorm:
    lea     rdi, [rel s_output_norm]
    call    match_len_cstr
    test    eax, eax
    jz      .chk_outw
    lea     rdi, [rel h_out_norm]
    jmp     .store_desc
.chk_outw:
    lea     rdi, [rel s_output_wt]
    call    match_len_cstr
    test    eax, eax
    jz      .chk_blk
    lea     rdi, [rel h_lmhead]
    jmp     .store_desc

.chk_blk:
    ; Must start with "blk."
    cmp     rcx, 6
    jb      .t_next
    cmp     dword [rsi], 0x2e6b6c62             ; "blk."
    jne     .t_next
    add     rsi, 4
    sub     rcx, 4
    ; Parse decimal layer number into eax until '.'
    xor     eax, eax
.dig_lp:
    test    rcx, rcx
    jz      .t_next
    movzx   r9d, byte [rsi]
    inc     rsi
    dec     rcx
    cmp     r9b, '.'
    je      .dig_done
    sub     r9d, '0'
    cmp     r9d, 9
    ja      .t_next
    imul    eax, 10
    add     eax, r9d
    jmp     .dig_lp
.dig_done:
    cmp     eax, 64                             ; ignore blk.64.* (MTP layer!)
    jae     .t_next
    mov     r13d, eax                           ; layer idx 0..63

    ; Match suffix (rsi, rcx) -> slot index in eax (-1 if unknown)
    ; Common slots 0..4
    lea     rdi, [rel s_attn_norm]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl0
    lea     rdi, [rel s_post_norm]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl1
    lea     rdi, [rel s_ffn_gate]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl2
    lea     rdi, [rel s_ffn_up]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl3
    lea     rdi, [rel s_ffn_down]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl4

    ; Check if Full Attn (layer % 4 == 3) or GDN
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .match_attn

    ; GDN slots 5..13
    lea     rdi, [rel s_attn_qkv]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl5
    lea     rdi, [rel s_attn_gate]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl6
    lea     rdi, [rel s_ssm_out]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl7
    lea     rdi, [rel s_ssm_alpha]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl8
    lea     rdi, [rel s_ssm_beta]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl9
    lea     rdi, [rel s_ssm_conv]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl10
    lea     rdi, [rel s_ssm_a]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl11
    lea     rdi, [rel s_ssm_dt]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl12
    lea     rdi, [rel s_ssm_norm]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl13
    jmp     .t_next

.match_attn:
    ; Full Attn slots 5..10
    lea     rdi, [rel s_attn_q]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl5
    lea     rdi, [rel s_attn_k]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl6
    lea     rdi, [rel s_attn_v]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl7
    lea     rdi, [rel s_attn_out]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl8
    lea     rdi, [rel s_attn_qnorm]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl9
    lea     rdi, [rel s_attn_knorm]
    call    match_len_cstr
    test    eax, eax
    jnz     .sl10
    jmp     .t_next

.sl0:  mov eax, 0  ; jmp .slot_ok
       jmp .slot_ok
.sl1:  mov eax, 1  ; jmp .slot_ok
       jmp .slot_ok
.sl2:  mov eax, 2
       jmp .slot_ok
.sl3:  mov eax, 3
       jmp .slot_ok
.sl4:  mov eax, 4
       jmp .slot_ok
.sl5:  mov eax, 5
       jmp .slot_ok
.sl6:  mov eax, 6
       jmp .slot_ok
.sl7:  mov eax, 7
       jmp .slot_ok
.sl8:  mov eax, 8
       jmp .slot_ok
.sl9:  mov eax, 9
       jmp .slot_ok
.sl10: mov eax, 10
       jmp .slot_ok
.sl11: mov eax, 11
       jmp .slot_ok
.sl12: mov eax, 12
       jmp .slot_ok
.sl13: mov eax, 13

.slot_ok:
    shl     r13, 4                              ; layer * 16
    add     r13, rax                            ; layer * 16 + slot
    shl     r13, 5                              ; * 32 (HDESC_SIZE)
    lea     rdi, [rel h_layers]
    add     rdi, r13

.store_desc:
    mov     [rdi + HDESC_DATA], rdx
    mov     [rdi + HDESC_QTYPE], ebp
    mov     [rdi + HDESC_ROWB], r8d
    mov     [rdi + HDESC_NROWS], r11d
    mov     [rdi + HDESC_NE0], r10d

.t_next:
    dec     r15
    jmp     .t_lp

.t_done:
    ; Initialize GGUF BPE tokenizer!
    call    gg_tokenizer_init
    test    rax, rax
    js      .fail

    lea     rdi, [rel msg_gguf_ok]
    call    sys_write_str
    xor     eax, eax
    jmp     .ret

.fail_close:
    mov     rdi, r12
    call    sys_close
.fail:
    mov     eax, [rel g_gguf_fd_p1]
    test    eax, eax
    jz      .fail_msg
    mov     dword [rel g_gguf_fd_p1], 0
    lea     edi, [eax - 1]
    call    sys_close
.fail_msg:
    lea     rdi, [rel msg_gguf_err]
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
; Slab bump allocator on active GPU rank (edi = rank, rsi = nbytes) -> rax = gpu_va
; ============================================================================
is_minor_qtype:
    cmp     eax, QT_Q8_0
    je      .imq_yes
    cmp     eax, QT_Q4_K
    je      .imq_yes
    cmp     eax, QT_IQ4_NL
    je      .imq_yes
    cmp     eax, QT_IQ4_XS
    je      .imq_yes
    xor     eax, eax
    ret
.imq_yes:
    mov     eax, 1
    ret

; Decide Track AxB target qtype:
;   decide_target_qt(eax = raw_qtype, ecx = flags, rsi = hdesc_ptr, r9 = layer_hdesc_or_0) -> eax = target_qt
;   Preserves r8d, r9, r10d, r11d, r12..r15, rbx, rbp, rsi, rdi, ecx.
decide_target_qt:
    cmp     dword [rel g_decode_compact], 0
    je      .dtq_chk_raw
    test    ecx, (SH_TAB_DP | SH_TAB_HSK | SH_TAB_DUAL)
    jz      .dtq_normal                         ; preserve P3-2 FP16 W_ab (SL_GDN_ALPHA/BETA)!
    cmp     eax, QT_Q5_K
    je      .dtq_cp5
    cmp     eax, QT_Q6_K
    je      .dtq_cp6
    cmp     eax, QT_Q4_K
    je      .dtq_cp4
    cmp     eax, QT_IQ4_XS
    je      .dtq_cpiq4xs
    cmp     eax, QT_IQ4_NL
    je      .dtq_cpiq4nl
    cmp     eax, QT_Q8_0
    je      .dtq_cp8
    ret
.dtq_cp8:
    mov     eax, QT_Q8_0_CP
    ret
.dtq_cp5:
    mov     eax, QT_Q5K_CP
    ret
.dtq_cp6:
    mov     eax, QT_Q6K_CP
    ret
.dtq_cp4:
    mov     eax, QT_Q4K_CP
    ret
.dtq_cpiq4xs:
    mov     eax, QT_IQ4XS_CP
    ret
.dtq_cpiq4nl:
    mov     eax, QT_IQ4_CP
    ret
.dtq_chk_raw:
    cmp     dword [rel g_decode_raw], 0
    je      .dtq_normal
    test    ecx, (SH_TAB_DP | SH_TAB_HSK | SH_TAB_DUAL)
    jnz     .dtq_raw                            ; Q19b: keep all 400 GEMMs raw; preserve P3-2 FP16 W_ab!
.dtq_normal:
    test    ecx, SH_PREDEQ
    jz      .dtq_raw
    cmp     eax, QT_Q5_K
    je      .dtq_q5
    cmp     eax, QT_Q6_K
    je      .dtq_q6
    mov     edx, eax
    call    is_minor_qtype
    test    eax, eax
    jz      .dtq_restore
    mov     eax, QT_F16
    ret
.dtq_restore:
    mov     eax, edx
    ret
.dtq_q6:
%ifdef TRACKAB_Q5_ONLY
    ret
%endif
.dtq_q5:
%if TRACKAB_STAGE == 0
    ret
%elif TRACKAB_STAGE == 1
    ; Q14a: Single-layer blk.0.ffn_up gate (exercises repack + mixed dual F16/Q5K on L0!)
    lea     rdx, [rel h_layers + SL_FFN_UP * HDESC_SIZE]
    cmp     rsi, rdx
    je      .dtq_repack
    ret
%else
  %if TRACKAB_STAGE >= 2
    test    ecx, SH_TAB_DP
    jnz     .dtq_repack
  %endif
  %if TRACKAB_STAGE >= 3
    test    ecx, SH_TAB_HSK
    jnz     .dtq_repack
  %endif
  %if TRACKAB_STAGE >= 4
    test    ecx, SH_TAB_DUAL
    jz      .dtq_raw
    %ifdef TRACKAB_DUAL_HOMOG_ONLY
    test    r9, r9
    jz      .dtq_raw
    mov     edx, [r9 + SL_FFN_GATE*HDESC_SIZE + HDESC_QTYPE]
    cmp     edx, [r9 + SL_FFN_UP*HDESC_SIZE + HDESC_QTYPE]
    je      .dtq_repack
    %else
    jmp     .dtq_repack
    %endif
  %endif
    ret
%endif
.dtq_repack:
    test    ecx, SH_P1_SOA16
    jz      .dtq_raw
    cmp     eax, QT_Q5_K
    jne     .dtq_ret_q6
    ; For mixed FFN Dual-GEMM layers (SL_FFN_GATE qtype != SL_FFN_UP qtype), repack Q5_K
    ; into Q6-compatible SOA16 6-bit layout (QT_Q5K_Q6FMT_SOA16=118, bit-exact FP32) so
    ; ALL 8 warps execute ONE single K-loop with ZERO L0 I-Cache thrash!
    test    ecx, SH_TAB_DUAL
    jz      .dtq_ret_q5
    test    r9, r9
    jz      .dtq_ret_q5
    mov     edx, [r9 + SL_FFN_GATE*HDESC_SIZE + HDESC_QTYPE]
    cmp     edx, [r9 + SL_FFN_UP*HDESC_SIZE + HDESC_QTYPE]
    je      .dtq_ret_q5
    mov     eax, QT_Q5K_Q6FMT_SOA16
    ret
.dtq_ret_q5:
    mov     eax, QT_Q5K_SOA16
    ret
.dtq_ret_q6:
    mov     eax, QT_Q6K_SOA16
    ret
.dtq_raw:
    ret

presum_add:
    push    rbx
    push    r12
    mov     r8d, ecx
    and     r8d, 0xff
    mov     eax, [rsi + HDESC_QTYPE]
    mov     r10d, eax
    call    decide_target_qt
    cmp     eax, r10d
    je      .ps_raw
    mov     r11d, eax
    mov     eax, [rsi + HDESC_NE0]
    mov     edx, [rsi + HDESC_NROWS]
    imul    rax, rdx
    shr     rax, 8
    cmp     r8d, SH_FULL
    je      .ps_sb_ok
    shr     rax, 1
.ps_sb_ok:
    cmp     r11d, QT_F16
    jne     .ps_chk_cp
    shl     rax, 9                              ; local_sb * 512 (FP16)
    jmp     .ps_pack
.ps_chk_cp:
    cmp     r11d, QT_Q5K_CP
    je      .ps_cp5
    cmp     r11d, QT_Q6K_CP
    je      .ps_cp6
    cmp     r11d, QT_Q4K_CP
    je      .ps_cp4
    cmp     r11d, QT_IQ4XS_CP
    je      .ps_cpiq4
    cmp     r11d, QT_IQ4_CP
    je      .ps_cpiq4
    cmp     r11d, QT_Q8_0_CP
    je      .ps_cp8
.ps_4k:
    shl     rax, 8                              ; local_sb * 256 (4K/SOA16)
    jmp     .ps_pack
.ps_cp5:
    imul    rax, 192                            ; Q5K_CP: 192 B/SB
    jmp     .ps_pack
.ps_cp6:
    imul    rax, 224                            ; Q6K_CP: 224 B/SB
    jmp     .ps_pack
.ps_cp4:
    imul    rax, 160                            ; Q4K_CP: 160 B/SB
    jmp     .ps_pack
.ps_cpiq4:
    imul    rax, 144                            ; IQ4_CP4: 144 B/SB (576 B/4-row SB)
    jmp     .ps_pack
.ps_cp8:
    imul    rax, 272                            ; Q8_0_RD32: 272 B/SB (0 extra VRAM!)
    jmp     .ps_pack
.ps_raw:
    mov     eax, [rsi + HDESC_ROWB]
    mov     edx, [rsi + HDESC_NROWS]
    imul    rax, rdx
    cmp     r8d, SH_FULL
    je      .ps_pack
    shr     rax, 1
.ps_pack:
    lea     r12, [rax + 255]
    and     r12, -256
    mov     edx, SLAB_MAX_BYTES
    cmp     r12, rdx
    ja      .ps_ovf
    mov     rax, [rel g_sim_off]
    lea     rcx, [rax + r12]
    cmp     rcx, rdx
    jbe     .ps_fits
    mov     rbx, [rel g_sim_cur]
    lea     rdx, [rax + 0x1fffff]
    and     rdx, -0x200000
    mov     [g_slab_sz + rbx*8], rdx
    add     [rel g_slab_alloc_b], rdx
    inc     rbx
    cmp     rbx, MAX_SLABS
    jae     .ps_ovf
    mov     [rel g_sim_cur], rbx
    mov     qword [rel g_sim_off], 0
    xor     eax, eax
.ps_fits:
    add     rax, r12
    mov     [rel g_sim_off], rax
    xor     eax, eax
    pop     r12
    pop     rbx
    ret
.ps_ovf:
    mov     rax, -1
    pop     r12
    pop     rbx
    ret

slab_alloc:
    push    rbx
    push    r12
    mov     ebx, edi                            ; rank (0 or 1)
    lea     r12, [rsi + 255]
    and     r12, -256                           ; 256B aligned

    mov     rax, [g_slab_off + rbx*8]
    lea     rcx, [rax + r12]
    mov     edx, SLAB_MAX_BYTES                 ; unsigned 3.5 GiB (0x00000000E0000000)
    cmp     rcx, rdx
    jbe     .fits

    ; Advance to next slab!
    inc     qword [g_slab_cur + rbx*8]
    mov     qword [g_slab_off + rbx*8], 0
    xor     eax, eax
.fits:
    mov     rdx, [g_slab_cur + rbx*8]
    cmp     rdx, [rel g_slab_count]
    jae     .slab_fail
    lea     rcx, [rax + r12]
    cmp     rcx, [g_slab_sz + rdx*8]
    ja      .slab_fail
    mov     rcx, rbx
    shl     rcx, 3                              ; rank * MAX_SLABS(8)!
    add     rcx, rdx
    mov     rcx, [g_slab_va + rcx*8]
    add     rax, rcx                            ; gpu_va!
    add     [g_slab_off + rbx*8], r12
    add     [g_slab_total + rbx*8], r12
    pop     r12
    pop     rbx
    ret
.slab_fail:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; Ensure rsi (rounded to 256B) fits contiguously in current simulated slab; if not, seal & advance!
presum_ensure_room:
    lea     rax, [rsi + 255]
    and     rax, -256
    mov     rcx, [rel g_sim_off]
    lea     rdx, [rcx + rax]
    mov     r8d, SLAB_MAX_BYTES
    cmp     rdx, r8
    jbe     .per_ok
    mov     r9, [rel g_sim_cur]
    lea     rdx, [rcx + 0x1fffff]
    and     rdx, -0x200000
    mov     [g_slab_sz + r9*8], rdx
    add     [rel g_slab_alloc_b], rdx
    inc     r9
    cmp     r9, MAX_SLABS
    jae     .per_ovf
    mov     [rel g_sim_cur], r9
    mov     qword [rel g_sim_off], 0
.per_ok:
    xor     eax, eax
    ret
.per_ovf:
    mov     rax, -1
    ret

; Exact upload-time mirror of presum_ensure_room(edi = rank, rsi = nbytes)!
slab_ensure_room:
    mov     eax, edi
    lea     rcx, [rsi + 255]
    and     rcx, -256
    mov     rdx, [g_slab_off + rax*8]
    add     rdx, rcx
    mov     r8d, SLAB_MAX_BYTES
    cmp     rdx, r8
    jbe     .ser_ok
    inc     qword [g_slab_cur + rax*8]
    mov     qword [g_slab_off + rax*8], 0
    mov     rdx, [g_slab_cur + rax*8]
    cmp     rdx, [rel g_slab_count]
    jae     .ser_fail
.ser_ok:
    xor     eax, eax
    ret
.ser_fail:
    mov     rax, -1
    ret

; ============================================================================
; Stream raw host chunk to GPU VRAM via 16 MiB staging buffer:
;   dma_stream(rdi = gpu_dst_va, rsi = host_src, rdx = nbytes)
; ============================================================================
safe_dma_copy:
    push    r8
    push    r9
    push    r10
    push    r11
    call    gpu_dma_copy
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    ret

dma_stream:
    push    r8
    push    r9
    push    r10
    push    r11
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi                            ; gpu_dst
    mov     r12, rsi                            ; host_src
    mov     r13, rdx                            ; rem
.lp:
    test    r13, r13
    jz      .dn
    mov     rcx, r13
    cmp     rcx, STAGE_BYTES
    jbe     .sz_ok
    mov     rcx, STAGE_BYTES
.sz_ok:
    push    rcx
    mov     rdi, [rel g_stage_va]
    mov     rsi, r12
    rep     movsb
    sfence
    pop     rdx
    push    rdx
    mov     rdi, rbx
    mov     rsi, [rel g_stage_va]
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
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    ret

; ============================================================================
; Upload ONE tensor with exact TP=2 sharding mode to active GPU rank!
;   upload_tensor(edi = rank, rsi = hdesc_ptr, rdx = gslot_ptr, ecx = shard_mode)
; ============================================================================
upload_tensor:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72

    mov     [rsp + 0], rdi                      ; rank
    mov     r12, rsi                            ; hdesc
    mov     r13, rdx                            ; gslot
    mov     eax, ecx
    and     eax, 0xff
    mov     [rsp + 8], rax                      ; base shard_mode

    mov     r14, [r12 + HDESC_DATA]             ; host base
    mov     ebp, [r12 + HDESC_ROWB]             ; row_bytes
    mov     r15d, [r12 + HDESC_NROWS]           ; n_rows
    mov     eax, [r12 + HDESC_QTYPE]
    mov     [rsp + 36], eax                     ; raw_qtype
    mov     [r13 + GSLOT_QTYPE], eax

    call    decide_target_qt                    ; eax = target_qt (uses ecx=flags, rsi=hdesc, r9=layer_hdesc)
    mov     [rsp + 32], eax                     ; target_qt

    mov     rax, rbp
    imul    rax, r15
    mov     r8d, [rsp + 8]
    cmp     r8d, SH_FULL
    je      .sz_full
    shr     rax, 1
.sz_full:
    mov     rbx, rax                            ; local_raw_bytes

    mov     ecx, [rsp + 36]
    cmp     ecx, QT_F32
    je      .sb_f32
    mov     eax, [r12 + HDESC_NE0]
    imul    rax, r15
    shr     rax, 8
    cmp     r8d, SH_FULL
    je      .sb_ok
    shr     rax, 1
    jmp     .sb_ok
.sb_f32:
    mov     rax, rbx
.sb_ok:
    mov     [r13 + GSLOT_SB], eax
    mov     [rsp + 40], eax                     ; local_sb

    mov     eax, [rsp + 32]                     ; target_qt
    cmp     eax, [rsp + 36]                     ; == raw_qtype?
    jne     .alloc_predeq

    mov     edi, [rsp + 0]
    mov     rsi, rbx
    call    slab_alloc
    test    rax, rax
    jz      .ut_fail
    mov     [r13 + GSLOT_VA], rax
    mov     [rsp + 16], rax
    jmp     .dispatch_mode

.alloc_predeq:
    cmp     rbx, ACT_STAGE_MAX
    ja      .ut_fail
    mov     esi, [rsp + 40]
    cmp     dword [rsp + 32], QT_F16
    jne     .alloc_chk_cp
    shl     rsi, 9                              ; local_sb * 512 bytes (FP16)
    jmp     .alloc_do_slab
.alloc_chk_cp:
    cmp     dword [rsp + 32], QT_Q5K_CP
    je      .alloc_cp5
    cmp     dword [rsp + 32], QT_Q6K_CP
    je      .alloc_cp6
    cmp     dword [rsp + 32], QT_Q4K_CP
    je      .alloc_cp4
    cmp     dword [rsp + 32], QT_IQ4XS_CP
    je      .alloc_cpiq4
    cmp     dword [rsp + 32], QT_IQ4_CP
    je      .alloc_cpiq4
    cmp     dword [rsp + 32], QT_Q8_0_CP
    je      .alloc_cp8
.alloc_4k_sz:
    shl     rsi, 8                              ; local_sb * 256 bytes (4K tile = 1 B/wt!)
    jmp     .alloc_do_slab
.alloc_cp5:
    imul    rsi, 192
    jmp     .alloc_do_slab
.alloc_cp6:
    imul    rsi, 224
    jmp     .alloc_do_slab
.alloc_cp4:
    imul    rsi, 160
    jmp     .alloc_do_slab
.alloc_cpiq4:
    imul    rsi, 144
    jmp     .alloc_do_slab
.alloc_cp8:
    imul    rsi, 272
.alloc_do_slab:
    mov     edi, [rsp + 0]
    call    slab_alloc
    test    rax, rax
    jz      .ut_fail
    mov     [r13 + GSLOT_VA], rax
    mov     [rsp + 48], rax                     ; perm_va
    mov     eax, [rsp + 32]
    cmp     eax, QT_IQ4XS_CP
    jne     .alloc_qt_ok
    mov     eax, QT_IQ4_CP                      ; unified IQ4_CP4 runtime qtype!
.alloc_qt_ok:
    mov     [r13 + GSLOT_QTYPE], eax            ; target_qt
    mov     edi, [rsp + 0]
    call    q38_get_act_va
    mov     [rsp + 56], rax                     ; act_va (raw staging)
    mov     [rsp + 16], rax                     ; dma_dst_va = act_va

.dispatch_mode:

    ; Dispatch on shard_mode
    mov     r8d, [rsp + 8]
    cmp     r8d, SH_FULL
    je      .do_full
    cmp     r8d, SH_ROW_HALF
    je      .do_row_half
    cmp     r8d, SH_COL_HALF
    je      .do_col_half
    cmp     r8d, SH_ROW_VPERM
    je      .do_row_vperm
    cmp     r8d, SH_COL_VPERM
    je      .do_col_vperm
    cmp     r8d, SH_CONV_QKV_VPERM_T
    je      .do_conv_qkv_vperm_t
    jmp     .do_qkv_vperm

.do_full:
    mov     rdi, [rsp + 16]
    mov     rsi, r14
    mov     rdx, rbx
    call    dma_stream
    jmp     .done

.do_row_half:
    mov     rsi, r14
    cmp     dword [rsp + 0], 0
    je      .rh0
    add     rsi, rbx                            ; rank 1 = second half!
.rh0:
    mov     rdi, [rsp + 16]
    mov     rdx, rbx
    call    dma_stream
    jmp     .done

.do_row_vperm:
    ; 6 equal row-blocks of size blk_sz = full_bytes / 6 = local_bytes / 3!
    ; (Also works for 1D 48-float ssm_a/ssm_dt since row_bytes = 192, n_rows = 1 -> blk_sz = 32B!)
    mov     rax, rbx
    xor     edx, edx
    mov     rcx, 3
    div     rcx
    mov     r9, rax                             ; blk_sz = local_bytes / 3
    ; Copy blocks {0, 2, 4} for rank 0 or {1, 3, 5} for rank 1
    mov     r10, [rsp + 16]                     ; dst_va
    mov     r11, r14                            ; src
    cmp     dword [rsp + 0], 0
    je      .rvp0
    add     r11, r9                             ; rank 1 starts at block 1
.rvp0:
    mov     dword [rsp + 24], 3
.rvp_lp:
    mov     rdi, r10
    mov     rsi, r11
    mov     rdx, r9
    call    dma_stream
    add     r10, r9
    lea     r11, [r11 + r9*2]
    dec     dword [rsp + 24]
    jnz     .rvp_lp
    jmp     .done

.do_qkv_vperm:
    ; n_rows = 10240: Q(2048) + K(2048) + V(6144 = 6 x 1024)!
    ; Each 1024-row chunk = 1024 * row_bytes!
    mov     r9, rbp
    shl     r9, 10                              ; chunk = 1024 * row_bytes
    mov     r10, [rsp + 16]                     ; dst_va
    mov     eax, [rsp + 0]                      ; rank (0 or 1)
    ; 1. Q half (rank * chunk)
    mov     rsi, r14
    test    eax, eax
    jz      .qv_q0
    add     rsi, r9
.qv_q0:
    mov     rdi, r10
    mov     rdx, r9
    call    dma_stream
    add     r10, r9
    ; 2. K half ((2 + rank) * chunk)
    lea     rsi, [r14 + r9*2]
    cmp     dword [rsp + 0], 0
    je      .qv_k0
    add     rsi, r9
.qv_k0:
    mov     rdi, r10
    mov     rdx, r9
    call    dma_stream
    add     r10, r9
    ; 3. V perm: blocks {4, 6, 8} (rank 0) or {5, 7, 9} (rank 1)
    lea     r11, [r14 + r9*4]
    cmp     dword [rsp + 0], 0
    je      .qv_v0
    add     r11, r9
.qv_v0:
    mov     dword [rsp + 24], 3
.qv_lp:
    mov     rdi, r10
    mov     rsi, r11
    mov     rdx, r9
    call    dma_stream
    add     r10, r9
    lea     r11, [r11 + r9*2]
    dec     dword [rsp + 24]
    jnz     .qv_lp
    jmp     .done

.do_conv_qkv_vperm_t:
    ; C3: Gather 5 selected 1024-row blocks {0+r, 2+r, 4+r, 6+r, 8+r} of [10240, 4] f32 (row_bytes=16)
    ;     and transpose into [4, 5120] f32 (81,920 bytes << STAGE_BYTES) in [g_stage_va], then 1 DMA!
    ;     Tap k (0..3) sits at [g_stage_va + k*20480 + ch*4] (ch = 0..5119).
    mov     rdi, [rel g_stage_va]               ; dst_base
    mov     r8d, [rsp + 0]                      ; rank (0 or 1)
    xor     r9d, r9d                            ; blk_i = 0..4 (src_blk = blk_i*2 + rank)
    xor     r10d, r10d                          ; ch = 0..5119
.cvt_blk:
    lea     rax, [r9*2 + r8]                    ; src_blk in {0,2,4,6,8} or {1,3,5,7,9}
    shl     rax, 14                             ; * 1024 * 16 = 16,384 bytes/block
    lea     rsi, [r14 + rax]                    ; src_ptr = &host[src_blk*1024][0]
    mov     ecx, 1024                           ; 1024 channels per block
.cvt_row:
    mov     eax, [rsi + 0]
    mov     [rdi + r10*4 + 0],     eax          ; tap 0
    mov     eax, [rsi + 4]
    mov     [rdi + r10*4 + 20480], eax          ; tap 1
    mov     eax, [rsi + 8]
    mov     [rdi + r10*4 + 40960], eax          ; tap 2
    mov     eax, [rsi + 12]
    mov     [rdi + r10*4 + 61440], eax          ; tap 3
    add     rsi, 16
    inc     r10
    dec     ecx
    jnz     .cvt_row
    inc     r9d
    cmp     r9d, 5
    jl      .cvt_blk
    sfence
    mov     rdi, [rsp + 16]                     ; dst_gpu_va
    mov     rsi, [rel g_stage_va]
    mov     rdx, 81920                          ; 4 * 5120 * 4 bytes
    call    safe_dma_copy
    jmp     .done

.do_col_half:
    ; Pack each row's half (half_row = row_bytes / 2) into staging buffer & flush!
    mov     r9, rbp
    shr     r9, 1                               ; half_row_bytes
    mov     r10, [rsp + 16]                     ; gpu_dst
    mov     r11, r14                            ; host_row_ptr
    cmp     dword [rsp + 0], 0
    je      .ch0
    add     r11, r9                             ; rank 1 starts at second half of each row
.ch0:
    xor     ebx, ebx                            ; staged_bytes
    mov     [rsp + 24], r15                     ; rem_rows
.ch_lp:
    cmp     qword [rsp + 24], 0
    je      .ch_flush
    ; Flush if staged + half_row > STAGE_BYTES
    lea     rax, [rbx + r9]
    cmp     rax, STAGE_BYTES
    jbe     .ch_copy
    mov     rdi, r10
    mov     rsi, [rel g_stage_va]
    mov     rdx, rbx
    sfence
    call    safe_dma_copy
    add     r10, rbx
    xor     ebx, ebx
.ch_copy:
    mov     rdi, [rel g_stage_va]
    add     rdi, rbx
    mov     rsi, r11
    mov     rcx, r9
    rep     movsb
    add     rbx, r9
    add     r11, rbp                            ; next full row
    dec     qword [rsp + 24]
    jmp     .ch_lp
.ch_flush:
    test    rbx, rbx
    jz      .done
    sfence
    mov     rdi, r10
    mov     rsi, [rel g_stage_va]
    mov     rdx, rbx
    call    safe_dma_copy
    jmp     .done

.do_col_vperm:
    ; Each row has 6 equal col-groups (grp = row_bytes / 6).
    ; Copy groups {0,2,4} (rank 0) or {1,3,5} (rank 1) per row into staging & flush!
    mov     rax, rbp
    xor     edx, edx
    mov     rcx, 6
    div     rcx
    mov     r9, rax                             ; grp_bytes = row_bytes / 6
    lea     r8, [r9 + r9*2]                     ; out_row_bytes = 3 * grp_bytes
    mov     r10, [rsp + 16]                     ; gpu_dst
    mov     r11, r14                            ; host_row_ptr
    cmp     dword [rsp + 0], 0
    je      .cvp0
    add     r11, r9                             ; rank 1 starts at group 1
.cvp0:
    xor     ebx, ebx                            ; staged_bytes
    mov     [rsp + 24], r15                     ; rem_rows
.cvp_lp:
    cmp     qword [rsp + 24], 0
    je      .cvp_flush
    lea     rax, [rbx + r8]
    cmp     rax, STAGE_BYTES
    jbe     .cvp_copy
    sfence
    mov     rdi, r10
    mov     rsi, [rel g_stage_va]
    mov     rdx, rbx
    call    safe_dma_copy
    add     r10, rbx
    xor     ebx, ebx
.cvp_copy:
    mov     rdi, [rel g_stage_va]
    add     rdi, rbx
    ; Group 0 (or 1)
    mov     rsi, r11
    mov     rcx, r9
    rep     movsb
    ; Group 2 (or 3)
    lea     rsi, [r11 + r9*2]
    mov     rcx, r9
    rep     movsb
    ; Group 4 (or 5)
    lea     rsi, [r11 + r9*4]
    mov     rcx, r9
    rep     movsb
    add     rbx, r8
    add     r11, rbp
    dec     qword [rsp + 24]
    jmp     .cvp_lp
.cvp_flush:
    test    rbx, rbx
    jz      .done
    sfence
    mov     rdi, r10
    mov     rsi, [rel g_stage_va]
    mov     rdx, rbx
    call    safe_dma_copy

.done:
    mov     eax, [rsp + 32]                     ; target_qt
    cmp     eax, [rsp + 36]                     ; == raw_qtype?
    je      .ut_ok
    cmp     eax, QT_F16
    jne     .ut_repack
    mov     edi, [rsp + 0]                      ; rank
    mov     esi, [rsp + 36]                     ; raw_qtype
    mov     rdx, [rsp + 48]                     ; dst_f16_va = perm_va
    mov     rcx, [rsp + 56]                     ; src_raw_va = act_va
    mov     r8d, [rsp + 40]                     ; total_sb
    call    q38_predeq_tensor
    jmp     .ut_chk_tr
.ut_repack:
    mov     r8d, [r12 + HDESC_NROWS]            ; M
    mov     r9d, [r12 + HDESC_NE0]              ; K
    mov     edx, [rsp + 8]                      ; base shard_mode (0..5)
    cmp     edx, SH_COL_HALF
    je      .rp_col
    cmp     edx, SH_COL_VPERM
    je      .rp_col
    cmp     edx, SH_FULL
    je      .rp_dims_ok
    shr     r8d, 1                              ; row-sharded: M_loc = M / 2
    jmp     .rp_dims_ok
.rp_col:
    shr     r9d, 1                              ; col-sharded: K_loc = K / 2
.rp_dims_ok:
    mov     edi, [rsp + 0]                      ; rank
    mov     esi, [rsp + 32]                     ; target_qt (QT_*_SOA16 / QT_*_CP)
    mov     rdx, [rsp + 48]                     ; dst_4k_va = perm_va
    mov     rcx, [rsp + 56]                     ; src_raw_va = act_va
    call    q38_repack_tensor
.ut_chk_tr:
    test    rax, rax
    js      .ut_fail
    cmp     dword [rsp + 0], 0
    jne     .ut_ok
    cmp     dword [rsp + 32], QT_F16
    jne     .ut_inc_rp
    inc     qword [rel g_predeq_cnt]
    jmp     .ut_ok
.ut_inc_rp:
    inc     qword [rel g_repack_cnt]
.ut_ok:
    xor     eax, eax
    jmp     .ut_ret
.ut_fail:
    mov     rax, -1
.ut_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; q38_upload_weights() -> rax = 0 on success
; Assumes GPU 0 & GPU 1 already initialized via gpu_init(0) + gpu_init_peer(1)!
; ============================================================================
upload_lmhead_planar:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0],  edi
    mov     r12, rsi
    mov     r13, rdx

    call    gpu_set_active

    mov     eax, [r12 + HDESC_QTYPE]
    cmp     eax, QT_Q6_K
    jne     .ulp_fail
    cmp     dword [rel g_decode_compact], 0
    je      .ulp_qt_raw
    mov     eax, QT_Q6K_CP
.ulp_qt_raw:
    mov     [r13 + GSLOT_QTYPE], eax

    mov     ebp, [r12 + HDESC_ROWB]         ; 4200 B/row
    mov     r15d, [r12 + HDESC_NROWS]
    shr     r15d, 1                         ; M_local = 124160 (SH_ROW_HALF!)
    mov     eax, [r12 + HDESC_NE0]
    mov     [rsp + 24], eax                 ; save K = 5120
    imul    rax, r15
    shr     rax, 8
    mov     [r13 + GSLOT_SB], eax

    mov     rbx, rbp
    imul    rbx, r15                        ; local_raw_bytes = 521,472,000 B (host rank-1 offset!)
    mov     rsi, rbx
    cmp     dword [rel g_decode_compact], 0
    je      .ulp_alloc
    mov     eax, [r13 + GSLOT_SB]
    imul    rax, 224                        ; Q6K_RD32: 224 B/SB = 556,236,800 B!
    mov     rsi, rax
.ulp_alloc:
    mov     edi, [rsp + 0]
    call    slab_alloc
    test    rax, rax
    jz      .ulp_fail
    mov     [r13 + GSLOT_VA], rax
    mov     [rsp + 8], rax                  ; dst_base_va

    mov     edi, [rsp + 0]
    call    q38_get_act_va
    mov     [rsp + 16], rax                 ; act_va (77 MiB staging!)

    mov     r14, [r12 + HDESC_DATA]         ; host mmap base
    cmp     dword [rsp + 0], 0
    je      .ulp_r0
    add     r14, rbx                        ; CRITICAL: rank 1 -> rows 124160..248319!
.ulp_r0:
    xor     ebx, ebx
.ulp_lp:
    cmp     ebx, r15d
    jae     .ulp_ok
    mov     r12d, r15d
    sub     r12d, ebx
    cmp     r12d, 16384
    jbe     .ulp_cnt_ok
    mov     r12d, 16384                     ; 16384 * 4200 = 65.625 MiB <= 77 MiB G_ACT_VA!
.ulp_cnt_ok:
    mov     rax, rbx
    imul    rax, rbp
    lea     rsi, [r14 + rax]
    mov     rdx, r12
    imul    rdx, rbp
    mov     rdi, [rsp + 16]
    call    dma_stream

    cmp     dword [rel g_decode_compact], 0
    jne     .ulp_rp_rd32
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 16]
    mov     ecx, ebx
    mov     r8d, r12d
    mov     r9d, r15d
    call    q38_repack_lmhead_planar
    jmp     .ulp_rp_chk
.ulp_rp_rd32:
    mov     eax, [rsp + 24]                 ; K
    shr     eax, 8                          ; n_sb = K / 256
    imul    rax, 224                        ; n_sb * 224 B/row (dynamic!)
    imul    rax, rbx                        ; chunk row offset * row_bytes
    add     rax, [rsp + 8]
    mov     edi, [rsp + 0]                  ; rank
    mov     esi, QT_Q6K_CP                  ; Q6K_RD32 repack!
    mov     rdx, rax                        ; dst_chunk_va
    mov     rcx, [rsp + 16]                 ; src_raw_va (G_ACT_VA)
    mov     r8d, r12d                       ; M_chunk (multiple of 32!)
    mov     r9d, [rsp + 24]                 ; K = 5120
    call    q38_repack_tensor
.ulp_rp_chk:
    test    rax, rax
    js      .ulp_fail

    add     ebx, r12d
    jmp     .ulp_lp
.ulp_ok:
    cmp     dword [rsp + 0], 0
    jne     .ulp_done
    inc     qword [rel g_repack_cnt]
.ulp_done:
    xor     eax, eax
    jmp     .ulp_ret
.ulp_fail:
    mov     rax, -1
.ulp_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _q38_presum_all(edi = skip_embd) -> rax = total_slab_bytes or -1
_q38_presum_all:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi

    mov     qword [rel g_sim_cur], 0
    mov     qword [rel g_sim_off], 0
    mov     qword [rel g_slab_alloc_b], 0
    mov     qword [rel g_predeq_cnt], 0
    mov     qword [rel g_repack_cnt], 0

    %macro PS_GLOB 2
        lea     rsi, [rel %1]
        mov     ecx, %2
        xor     r9d, r9d
        call    presum_add
        test    rax, rax
        js      .psa_fail
    %endmacro
    %macro PS_SLOT 2
        lea     rsi, [r14 + (%1)*HDESC_SIZE]
        mov     ecx, %2
        mov     r9, r14
        call    presum_add
        test    rax, rax
        js      .psa_fail
    %endmacro

    test    r12d, r12d
    jnz     .ps_skip_embd
    PS_GLOB h_embd,     SH_FULL
.ps_skip_embd:
    PS_GLOB h_out_norm, SH_FULL
    PS_GLOB h_lmhead,   (SH_ROW_HALF | SH_TAB_DP)

    xor     r13d, r13d
.ps_lay_lp:
    mov     rax, r13
    shl     rax, 9
    lea     r14, [rel h_layers]
    add     r14, rax

    PS_SLOT SL_ATTN_NORM, SH_FULL
    PS_SLOT SL_POST_NORM, SH_FULL
    PS_SLOT SL_FFN_GATE,  (SH_ROW_HALF | SH_PREDEQ | SH_TAB_DUAL | SH_P1_SOA16)
    PS_SLOT SL_FFN_UP,    (SH_ROW_HALF | SH_PREDEQ | SH_TAB_DUAL | SH_P1_SOA16)
    PS_SLOT SL_FFN_DOWN,  (SH_COL_HALF | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)

    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .ps_attn

    PS_SLOT SL_GDN_QKV,   (SH_QKV_VPERM | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)
    PS_SLOT SL_GDN_GATE,  (SH_ROW_VPERM | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    PS_SLOT SL_GDN_OUT,   (SH_COL_VPERM | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)
    mov     esi, 491520                         ; contiguous [48, 5120] FP16 W_ab = 2 * 245760 B
    call    presum_ensure_room
    test    rax, rax
    js      .psa_fail
    PS_SLOT SL_GDN_ALPHA, (SH_ROW_VPERM | SH_PREDEQ)
    PS_SLOT SL_GDN_BETA,  (SH_ROW_VPERM | SH_PREDEQ)
    PS_SLOT SL_GDN_CONV,  SH_CONV_QKV_VPERM_T   ; transposed [4, 5120] f32
    PS_SLOT SL_GDN_A,     SH_ROW_VPERM
    PS_SLOT SL_GDN_DT,    SH_ROW_VPERM
    PS_SLOT SL_GDN_NORM,  SH_FULL
    jmp     .ps_lay_next
.ps_attn:
    PS_SLOT SL_ATT_Q,     (SH_ROW_HALF | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    PS_SLOT SL_ATT_K,     (SH_ROW_HALF | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    PS_SLOT SL_ATT_V,     (SH_ROW_HALF | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    PS_SLOT SL_ATT_O,     (SH_COL_HALF | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)
    PS_SLOT SL_ATT_QNORM, SH_FULL
    PS_SLOT SL_ATT_KNORM, SH_FULL
.ps_lay_next:
    inc     r13d
    cmp     r13d, 64
    jl      .ps_lay_lp

    %unmacro PS_GLOB 2
    %unmacro PS_SLOT 2

    mov     rax, [rel g_sim_off]
    mov     rbx, [rel g_sim_cur]
    test    rax, rax
    jz      .ps_no_tail
    lea     rdx, [rax + 0x1fffff]
    and     rdx, -0x200000
    mov     [g_slab_sz + rbx*8], rdx
    add     [rel g_slab_alloc_b], rdx
    inc     rbx
.ps_no_tail:
    mov     [rel g_slab_count], rbx
    mov     rax, [rel g_slab_alloc_b]
    jmp     .psa_ret
.psa_fail:
    mov     rax, -1
.psa_ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; i64 q38_gguf_estimate_vram_tp2(u64 *out_embd_bytes [rdi]) -> rax = per-GPU slab bytes incl. embd (or -1)
q38_gguf_estimate_vram_tp2:
    test    rdi, rdi
    jz      .gev_go
    lea     rsi, [rel h_embd]
    mov     eax, [rsi + HDESC_NROWS]
    mov     ecx, [rsi + HDESC_ROWB]
    imul    rax, rcx
    mov     [rdi], rax
.gev_go:
    xor     edi, edi
    jmp     _q38_presum_all

q38_upload_weights:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    ; Allocate shared 16 MiB cached sysmem staging buffer (mapped on BOTH GPUs!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, STAGE_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .u_fail
    mov     [rel g_stage_va], rax

    ; Exact dry-run pre-sum pass -> <= 3.5 GiB slabs + exact 2 MiB-aligned tail slab!
    mov     edi, [rel g_embed_host]
    call    _q38_presum_all
    test    rax, rax
    js      .u_fail

    ; Experiment G4 (--embed-host): allocate token_embd ONCE on Socket-0 NUMA Node 0 pinned host memory
    ; mapped into BOTH GPUs via NVRM_SYSMEM (0x3E) -> frees ~684 MiB/GPU VRAM (+2.6 us @ T=8)!
    cmp     dword [rel g_embed_host], 0
    je      .no_host_embd
    xor     edi, edi
    call    gpu_set_active
    lea     rsi, [rel h_embd]
    mov     eax, [rsi + HDESC_NROWS]
    mov     ecx, [rsi + HDESC_ROWB]
    imul    rax, rcx                            ; rax = total_bytes
    mov     r14, rax
    sub     rsp, 16
    mov     qword [rsp], 1                      ; nodemask = Node 0 (Socket 0, GPU 0/1 NUMA home)
    mov     eax, 238                            ; SYS_set_mempolicy
    mov     edi, 2                              ; MPOL_BIND
    mov     rsi, rsp
    mov     edx, 64
    syscall
    mov     rdi, r14
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED)
    call    gpu_alloc
    mov     r15, rax                            ; shared Dual-GPU cached pinned host VA
    mov     eax, 238                            ; SYS_set_mempolicy
    xor     edi, edi                            ; MPOL_DEFAULT
    xor     esi, esi
    xor     edx, edx
    syscall
    add     rsp, 16
    test    r15, r15
    jz      .u_fail
    cld
    mov     rdi, r15
    lea     rsi, [rel h_embd]
    mov     rsi, [rsi + HDESC_DATA]
    mov     rcx, r14
    shr     rcx, 3
    rep     movsq
    mov     rcx, r14
    and     rcx, 7
    rep     movsb
    sfence
    lea     rsi, [rel h_embd]
    mov     ecx, [rsi + HDESC_QTYPE]
    mov     eax, [rsi + HDESC_NE0]
    shr     eax, 8
    imul    eax, dword [rsi + HDESC_NROWS]      ; total_sb
    lea     rdx, [rel q38_gpu_embd]
    mov     [rdx + GSLOT_VA], r15
    mov     [rdx + GSLOT_QTYPE], ecx
    mov     [rdx + GSLOT_SB], eax
    mov     [rdx + GSLOT_SIZE + GSLOT_VA], r15
    mov     [rdx + GSLOT_SIZE + GSLOT_QTYPE], ecx
    mov     [rdx + GSLOT_SIZE + GSLOT_SB], eax
.no_host_embd:

    ; Loop rank r12 = 0, 1
    xor     r12d, r12d
.rank_lp:
    mov     edi, r12d
    call    gpu_set_active
    mov     qword [g_slab_cur + r12*8], 0
    mov     qword [g_slab_off + r12*8], 0
    mov     qword [g_slab_total + r12*8], 0

    ; Allocate exact pre-summed HBM2 slabs (each <= 3.5 GiB, 2 MiB aligned) on GPU r12
    xor     ebx, ebx
.slab_lp:
    cmp     rbx, [rel g_slab_count]
    jge     .slab_done
    mov     rdi, [g_slab_sz + rbx*8]
    xor     esi, esi
    lea     rax, [rel g_peer_enabled]
    test    rax, rax
    jz      .slab_alloc_go
    cmp     dword [rax], 0
    je      .slab_alloc_go
    lea     rax, [rel g_ssj_enabled]
    test    rax, rax
    jz      .slab_chk_ss
    cmp     dword [rax], 0
    jne     .slab_peer
.slab_chk_ss:
    lea     rax, [rel g_spec_sass_enabled]
    test    rax, rax
    jz      .slab_alloc_go
    cmp     dword [rax], 0
    je      .slab_alloc_go
.slab_peer:
    mov     esi, GPU_ALLOC_PEER
.slab_alloc_go:
    call    gpu_alloc
    test    rax, rax
    jz      .u_fail
    mov     rcx, r12
    shl     rcx, 3                              ; rank * MAX_SLABS(8)!
    add     rcx, rbx
    mov     [g_slab_va + rcx*8], rax
    inc     rbx
    jmp     .slab_lp
.slab_done:

    ; Upload global tensors: token_embd (FULL), output_norm (FULL), output.weight (ROW_HALF)
    mov     rax, r12
    shl     rax, 4                              ; * GSLOT_SIZE (16)

    cmp     dword [rel g_embed_host], 0
    jne     .up_skip_embd
    mov     edi, r12d
    lea     rsi, [rel h_embd]
    lea     rdx, [rel q38_gpu_embd]
    add     rdx, rax
    mov     ecx, SH_FULL
    xor     r9d, r9d
    call    upload_tensor
    test    rax, rax
    js      .u_fail
.up_skip_embd:

    mov     rax, r12
    shl     rax, 4
    mov     edi, r12d
    lea     rsi, [rel h_out_norm]
    lea     rdx, [rel q38_gpu_out_norm]
    add     rdx, rax
    mov     ecx, SH_FULL
    xor     r9d, r9d
    call    upload_tensor
    test    rax, rax
    js      .u_fail

    mov     rax, r12
    shl     rax, 4
    mov     edi, r12d
    lea     rsi, [rel h_lmhead]
    lea     rdx, [rel q38_gpu_lmhead]
    add     rdx, rax
    call    upload_lmhead_planar
    test    rax, rax
    js      .u_fail

    ; Upload all 64 layers (r13 = 0..63)
    xor     r13d, r13d
.lay_lp:
    ; hbase (r14) = &h_layers[r13 * 16]
    mov     rax, r13
    shl     rax, 9                              ; * (16 * 32 = 512)
    lea     r14, [rel h_layers]
    add     r14, rax
    ; gbase (r15) = &q38_gpu_layers[(r12*64 + r13) * 16]
    mov     rax, r12
    shl     rax, 6
    add     rax, r13
    shl     rax, 8                              ; * GLAYER_STRIDE (256)
    lea     r15, [rel q38_gpu_layers]
    add     r15, rax

    ; Macro-like inline uploads for common slots 0..4
    %macro UP_SLOT 2
        mov     edi, r12d
        lea     rsi, [r14 + (%1)*HDESC_SIZE]
        lea     rdx, [r15 + (%1)*GSLOT_SIZE]
        mov     ecx, %2
        mov     r9, r14
        call    upload_tensor
        test    rax, rax
        js      .u_fail
    %endmacro

    UP_SLOT SL_ATTN_NORM, SH_FULL
    UP_SLOT SL_POST_NORM, SH_FULL
    UP_SLOT SL_FFN_GATE,  (SH_ROW_HALF | SH_PREDEQ | SH_TAB_DUAL | SH_P1_SOA16)
    UP_SLOT SL_FFN_UP,    (SH_ROW_HALF | SH_PREDEQ | SH_TAB_DUAL | SH_P1_SOA16)
    UP_SLOT SL_FFN_DOWN,  (SH_COL_HALF | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)

    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .up_attn

    ; GDN layer (l % 4 != 3)
    UP_SLOT SL_GDN_QKV,   (SH_QKV_VPERM | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)
    UP_SLOT SL_GDN_GATE,  (SH_ROW_VPERM | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    UP_SLOT SL_GDN_OUT,   (SH_COL_VPERM | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)
    mov     edi, r12d
    mov     esi, 491520
    call    slab_ensure_room
    test    rax, rax
    js      .u_fail
    UP_SLOT SL_GDN_ALPHA, (SH_ROW_VPERM | SH_PREDEQ)
    UP_SLOT SL_GDN_BETA,  (SH_ROW_VPERM | SH_PREDEQ)
    mov     rax, [r15 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    add     rax, 245760
    cmp     rax, [r15 + SL_GDN_BETA*GSLOT_SIZE + GSLOT_VA]
    jne     .u_fail                             ; hard contiguity invariant for W_ab [48, 5120] FP16!
    UP_SLOT SL_GDN_CONV,  SH_CONV_QKV_VPERM_T   ; C3: transposed [4, 5120] f32!
    UP_SLOT SL_GDN_A,     SH_ROW_VPERM
    UP_SLOT SL_GDN_DT,    SH_ROW_VPERM
    UP_SLOT SL_GDN_NORM,  SH_FULL
    jmp     .lay_next

.up_attn:
    ; Full Attention layer (l % 4 == 3)
    UP_SLOT SL_ATT_Q,     (SH_ROW_HALF | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    UP_SLOT SL_ATT_K,     (SH_ROW_HALF | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    UP_SLOT SL_ATT_V,     (SH_ROW_HALF | SH_PREDEQ | SH_TAB_HSK | SH_P1_SOA16)
    UP_SLOT SL_ATT_O,     (SH_COL_HALF | SH_PREDEQ | SH_TAB_DP | SH_P1_SOA16)
    UP_SLOT SL_ATT_QNORM, SH_FULL
    UP_SLOT SL_ATT_KNORM, SH_FULL

.lay_next:
    inc     r13d
    cmp     r13d, 64
    jl      .lay_lp

    inc     r12d
    cmp     r12d, 2
    jl      .rank_lp

    lea     rdi, [rel msg_up_done]
    call    sys_write_str
    mov     rdi, [rel g_slab_total]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_up_alloc]
    call    sys_write_str
    mov     rdi, [rel g_slab_count]
    call    sys_print_u64
    lea     rdi, [rel msg_up_alloc2]
    call    sys_write_str
    mov     rdi, [rel g_slab_alloc_b]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_up_predeq]
    call    sys_write_str
    mov     rdi, [rel g_predeq_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_up_repack]
    call    sys_write_str
    mov     rdi, [rel g_repack_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_up_end]
    call    sys_write_str

    ; Unmap uploaded tensor-data pages while keeping [g_mmap_base, align_up(g_data_base, 4096))
    ; mapped so GGUF tokenizer KV metadata pointers (gg_tokens/gg_merges/word_ptr) stay valid.
    ; Then best-effort evict unmapped clean page-cache pages via fadvise64(POSIX_FADV_DONTNEED).
    mov     rax, [rel g_mmap_base]
    test    rax, rax
    jz      .u_rel_fd
    mov     rbx, [rel g_data_base]
    add     rbx, 4095
    and     rbx, -4096
    cmp     rbx, rax
    jb      .u_rel_fd
    mov     r12, rax
    add     r12, [rel g_mmap_size]
    cmp     r12, rbx
    jbe     .u_rel_fd
    mov     rdi, rbx
    mov     rsi, r12
    sub     rsi, rbx
    call    sys_munmap
    sub     rbx, [rel g_mmap_base]
    mov     [rel g_mmap_size], rbx
.u_rel_fd:
    mov     ebx, [rel g_gguf_fd_p1]
    test    ebx, ebx
    jz      .u_rel_done
    mov     dword [rel g_gguf_fd_p1], 0
    dec     ebx
    mov     edi, ebx
    call    sys_fadvise64_dontneed
    mov     edi, ebx
    call    sys_close
.u_rel_done:

    xor     eax, eax
    jmp     .u_ret
.u_fail:
    lea     rdi, [rel msg_up_err]
    call    sys_write_str
    mov     rax, -1
.u_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
