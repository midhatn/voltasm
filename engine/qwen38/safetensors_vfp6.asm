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
;   - Async multi-slot ping-pong H2D staging (up to 4 x 16 MiB, fallback 4 MiB)
;     with sequential OS readahead, shard-ordered dual-GPU dispatch, SH_FULL
;     single-pack broadcast, and parallel AVX2/SSE2 RD32 tile repacking!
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
%define ST_SYS_close            3
%define ST_SYS_fstat            5
%define ST_SYS_mmap             9
%define ST_SYS_munmap           11
%define ST_SYS_madvise          28
%define ST_SYS_clone            56
%define ST_SYS_exit             60
%define ST_SYS_futex            202
%define ST_SYS_sched_getaffinity 204
%define ST_SYS_fadvise64        221
%define ST_SYS_openat           257
%define ST_AT_FDCWD             -100
%define ST_O_RDONLY             0
%define ST_PROT_READ            1
%define ST_PROT_RW              3
%define ST_MAP_PRIVATE          2
%define ST_MAP_PRIV_ANON        0x22
%define ST_STAT_ST_SIZE         48
%define ST_POSIX_FADV_SEQUENTIAL 2
%define ST_POSIX_FADV_WILLNEED  3
%define ST_POSIX_FADV_DONTNEED  4
%define ST_MADV_SEQUENTIAL      2
%define ST_FUTEX_WAIT           0
%define ST_FUTEX_WAIT_PRIVATE   128
%define ST_FUTEX_WAKE_PRIVATE   129
%define ST_FUTEX_WAKE_ALL       0x7FFFFFFF
; CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD
;   | CLONE_CHILD_CLEARTID | CLONE_CHILD_SETTID
%define ST_CLONE_FLAGS          (0x00000100 | 0x00000200 | 0x00000400 | 0x00000800 | 0x00010000 | 0x00200000 | 0x01000000)

; --- Async NVC3B5 Copy Engine constants (exact mirror of nvrm.asm / nvrm_consts.inc) ---
%define ST_GPU_INIT_PB_VA           152
%define ST_GPU_SEM_SEQ              160
%define ST_PB_RING_OFF              0x1000      ; 4 x 256B PB slots (+0x1000..+0x13ff)
%define ST_PB_SLOT_STRIDE           0x100
%define ST_PB_SEM_OFF               0x8000      ; monotonic 64-bit completion sem
%define ST_NVM_HDR(subc, mthd, cnt) ((2 << 28) | ((cnt) << 16) | ((subc) << 13) | ((mthd) >> 2))
%define ST_NVC3B5_OFFSET_IN_UPPER   0x0400
%define ST_NVC3B5_LINE_LENGTH_IN    0x0418
%define ST_NVC3B5_LAUNCH_DMA        0x0300
%define ST_NVC3B5_DMA_COPY_PITCH_NP 0x00000182
%define ST_NVC36F_NON_STALL_INTR    0x0020
%define ST_NVC36F_SEM_ADDR_LO       0x005c
%define ST_NVC36F_SEM_EXEC_REL64    0x01100001

; --- GPU alloc flags (matching nvrm.asm / gguf_qwen38.asm) ---
%define ST_GPU_ALLOC_SYSMEM 1
%define ST_GPU_ALLOC_CPU    2
%define ST_GPU_ALLOC_LOW_VA 8
%define ST_GPU_ALLOC_CACHED 32
%define ST_GPU_ALLOC_PEER   64

; --- DIAMOND Quant Type IDs (matching kernels_diamond_vfp6_sm70.asm) ---
%define QT_F32              0
%define QT_F16              1
%define QT_VFP6_RD32        120         ; 6,400 B per [32 x 256] tile (6.250 bpw)
%define QT_I8G64_RD32       121         ; 8,448 B per [32 x 256] tile (8.250 bpw)
%define QT_U32_LUT          122         ; perm_to_vocab u32[vocab_size]
%define QT_I3G128_RD32      124         ; 3,200 B per [32 x 256] tile (3.125 bpw, g=128)
%define QT_I4G64_RD32       125         ; 4,352 B per [32 x 256] tile (4.250 bpw, g=64)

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
%define ST_STAGE_BYTES      (4 << 20)   ; minimum 4 MiB H2D staging slot (fallback)
%define ST_STAGE_SLOT_MAX   (16 << 20)  ; preferred 16 MiB per ping-pong slot
%define ST_MAX_STAGE_SLOTS  4           ; up to 4 x 16 MiB (2 slots/GPU for TP=2)
%define ST_RA_MAX_BYTES     (16 << 20)  ; bounded async WILLNEED lookahead cap
%define ST_RA_MIN_SHARD     (1 << 20)   ; only issue per-tensor WILLNEED on >=1 MiB shards
%define ST_MAX_WORKERS      8           ; max total loader threads (main + 7 clone workers)
%define ST_WORKER_STACK_SZ  (64 << 10)  ; 64 KiB private stack per worker (munmapped on exit)
%define ST_POOL_MIN_BYTES   (1 << 20)   ; spawn worker pool only when upload >= 1 MiB
%define ST_PAR_COPY_MIN     (512 << 10) ; parallel memcpy threshold (512 KiB)
%define ST_PAR_TILE_MIN     32          ; parallel tile-pack threshold (32 tiles)
%define ST_MAX_ORDER_SLOTS  (65 * 16)
%define ST_ORDER_STRIDE     32
%define ST_JOB_NONE         0
%define ST_JOB_MEMCPY       1
%define ST_JOB_P2D          2
%define ST_JOB_PRETILED     3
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
%define TREC_SHARD_IDX      252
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
; Optional async NVC3B5 hooks (weak: resolve to 0 in minimal standalone harnesses!)
extern gpu_submit_copy:weak
extern gpu_wait_u64:weak
extern g_gpu:weak
extern g_gpu1:weak
extern g_gpu_poisoned:weak
extern g_peer_enabled:weak
extern g_ssj_enabled:weak
extern g_spec_sass_enabled:weak

; Public API
global st_vfp6_load_dir
global st_vfp6_upload_tp2
global st_vfp6_upload_tp1_split
global st_vfp6_estimate_vram_tp2
global st_vfp6_needs_wf16_dq
global st_vfp6_close
global st_vfp6_find_tensor
global st_vfp6_tensor_count
global st_vfp6_shard_count
global st_gpu_layers, st_gpu_embd, st_gpu_out_norm, st_gpu_lmhead, st_gpu_perm_lut
global st_tensors
global st_perm_host_ptr
global st_frspec_pre_sharded
global g_vfp6_i8g64_v2, g_vfp6_i8g64_offset_bin, g_vfp6_meta_err, g_vfp6_v3
global st_parse_kv_v_center_file
global st_parse_dlsa_router_file
global dlsa_compute_vram_layout
global dlsa_plan_step

section .rodata
s_idx_file:     db "/model.safetensors.index.json", 0
s_single_file:  db "/model.safetensors", 0
s_qc_file:      db "/quantize_config.json", 0
s_ieo_str:      db "interleaved_even_odd", 0
s_weight_map:   db "weight_map", 0
s_metadata:     db "__metadata__", 0
s_fmt_ver:      db "format_version", 0
s_vfp6_v1:      db "diamond-vfp6-v1", 0
s_vfp6_v2:      db "diamond-vfp6-v2", 0
s_vfp6_v3:      db "diamond-vfp6-v3", 0
s_sc_shift:     db "i8g64_scale_shift", 0
s_off_bin:      db "i8g64_v2_offset_binary", 0
s_k_dtype:      db "dtype", 0
s_k_shape:      db "shape", 0
s_k_offsets:    db "data_offsets", 0
s_k_vcenter:    db "kv_v_center", 0
s_dk_hbias:     db "head_bias", 0
s_dk_logtau:    db "log_tau", 0
s_dk_wsal:      db "w_sal", 0
s_dk_wk:        db "W_k", 0
s_dk_wq:        db "W_q", 0
s_dm_bs:        db "block_size", 0
s_dm_lw:        db "local_window", 0
s_dm_topk:      db "far_topk_blocks", 0
s_dm_nkvh:      db "n_kv_heads", 0
s_dm_gqa:       db "gqa_groups", 0
s_dm_agg:       db "gqa_agg", 0
s_dm_stype:     db "sidecar_type", 0
s_dm_dnope:     db "d_nope", 0
s_dm_didx:      db "d_idx", 0
s_dm_nl:        db "n_full_layers", 0
s_dm_nqh:       db "n_q_heads", 0
s_dv_16:        db "16", 0
s_dv_1024:      db "1024", 0
s_dv_256:       db "256", 0
s_dv_4:         db "4", 0
s_dv_6:         db "6", 0
s_dv_lse:       db "logsumexp", 0
s_dv_dlsartr:   db "dlsa_router", 0
s_dv_192:       db "192", 0
s_dv_64:        db "64", 0
s_dv_24:        db "24", 0
align 8
; Compact descriptor table for the 5 published dlsa_router.safetensors tensors:
;   {dq name, dq dtype_str, dd ndim, dd align_b, dd d0,d1,d2,d3,d4, dd pad, dq full_bytes, dq dst_off, dq half_layer_bytes}
; Stride = 72 bytes per entry (5 entries = 360 bytes; 8-byte aligned).
dlsa_tdesc:
    dq s_dk_hbias,  s_dt_f32
    dd 3, 4, 16, 4, 6, 0, 0, 0
    dq 1536,    0,      48
    dq s_dk_logtau, s_dt_f32
    dd 2, 4, 16, 4, 0, 0, 0, 0
    dq 256,     768,    8
    dq s_dk_wsal,   s_dt_f32
    dd 3, 4, 16, 4, 192, 0, 0, 0
    dq 49152,   896,    1536
    dq s_dk_wk,     s_dt_f16
    dd 4, 2, 16, 4, 192, 64, 0, 0
    dq 1572864, 25472,  49152
    dq s_dk_wq,     s_dt_f16
    dd 5, 2, 16, 4, 6, 192, 64, 0
    dq 9437184, 811904, 294912
; Metadata key/expected-value pairs (11 entries x 16 B, NULL-terminated)
dlsa_meta_checks:
    dq s_dm_bs,    s_dv_16
    dq s_dm_lw,    s_dv_1024
    dq s_dm_topk,  s_dv_256
    dq s_dm_nkvh,  s_dv_4
    dq s_dm_gqa,   s_dv_6
    dq s_dm_agg,   s_dv_lse
    dq s_dm_stype, s_dv_dlsartr
    dq s_dm_dnope, s_dv_192
    dq s_dm_didx,  s_dv_64
    dq s_dm_nl,    s_dv_16
    dq s_dm_nqh,   s_dv_24
    dq 0, 0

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
s_suf_i3g128:   db ".i3g128", 0
s_suf_i4g64:    db ".i4g64", 0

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
g_vfp6_i8g64_v2:        resd 1          ; 0 = diamond-vfp6-v1, 1 = diamond-vfp6-v2/v3 (0x4800/-9.0h)
g_vfp6_i8g64_offset_bin: resd 1         ; 1 = i8g64 weights already offset-binary uint8(q+128)
g_vfp6_meta_err:        resd 1          ; 0 = ok, 1 = bad format_version, 2 = bad scale_shift, 3 = bad offset_binary
g_vfp6_v3:              resd 1          ; 1 = diamond-vfp6-v3 mixed INT3 g=128 + V100-FP6 hybrid
st_meta_fmt_seen:       resd 1          ; 0 = unset, 1 = v1, 2 = v2, 3 = v3
st_meta_shift_seen:     resd 1          ; 0 = unset, 1 = 1.0, 2 = 128.0
st_meta_offbin_seen:    resd 1          ; 0 = unset, 1 = "0", 2 = "1"
alignb 8
st_embd_host_va:    resq 1
st_frspec_pre_sharded: resd 1

; Per-GPU slab allocator & async ping-pong staging ring state
alignb 64
st_stage_va:        resq 1              ; currently acquired (quiescent) staging slot VA
st_stage_base_va:   resq 1              ; base VA returned by gpu_alloc
st_stage_alloc_sz:  resq 1              ; total allocated staging bytes
st_stage_slot_sz:   resq 1              ; bytes per staging slot (16/8/4 MiB)
st_stage_slots:     resq ST_MAX_STAGE_SLOTS
st_stage_pend_r0:   resq ST_MAX_STAGE_SLOTS
st_stage_pend_r1:   resq ST_MAX_STAGE_SLOTS
st_stage_nslots:    resd 1              ; 4, 2, or 1
st_stage_mask:      resd 1              ; st_stage_nslots - 1
st_stage_cur:       resd 1              ; active slot index (0..nslots-1)
st_async_enabled:   resd 1              ; 1 if async NVC3B5 submit/wait active
st_bcast_active:    resd 1              ; 1 during SH_FULL single-pack dual-rank upload
st_tp1_split:       resd 1              ; 1 during single-card TP=1 dual-half upload onto GPU 0
st_dma_err:         resd 1              ; sticky 1 on timeout / poison / DMA error
st_has_avx2:        resd 1              ; runtime CPUID AVX2+OSXSAVE flag
st_cur_parse_shard: resd 1              ; shard index populated by _st_parse_shard
st_bcast_delta:     resq 1              ; gslot[1].va - gslot[0].va during SH_FULL broadcast
st_total_up_bytes:  resq 1              ; total bytes scheduled for upload (pool threshold)
st_shard_ra_end:    resq ST_MAX_SHARDS  ; monotonic per-shard WILLNEED high-water mark
st_slab_va:         resq (2 * ST_MAX_SLABS)
st_slab_sz:         resq ST_MAX_SLABS
st_slab_cnt:        resq 1
st_slab_cur:        resq 2
st_slab_off:        resq 2
st_slab_total:      resq 2
st_sim_cur:         resq 1
st_sim_off:         resq 1

; Shard- & file-offset-ordered upload schedule (32B/entry: shard_idx, lay, slot, file_off, pref_bytes)
alignb 64
st_order_cnt:       resd 1
st_order_pad:       resd 1
st_order_tab:       resb (ST_MAX_ORDER_SLOTS * ST_ORDER_STRIDE)

; Zero-libc SYS_clone + SYS_futex transient loader worker pool (joined before return)
alignb 64
st_pool_nthreads:   resd 1              ; 1..ST_MAX_WORKERS (includes main thread 0)
st_pool_gen:        resd 1              ; monotonic dispatch generation (futex word)
st_pool_shutdown:   resd 1              ; 1 when tearing down pool
st_pool_pending:    resd 1              ; in-flight worker count for active batch
st_pool_ctid:       resd ST_MAX_WORKERS ; kernel CLONE_CHILD_CLEARTID futex words
st_pool_stacks:     resq ST_MAX_WORKERS ; anon mmap bases for workers 1..N-1

; Shared read-only parallel batch job descriptor (immutable during worker execution)
alignb 64
st_job_kind:        resd 1              ; ST_JOB_*
st_job_tile_bytes:  resd 1
st_job_count:       resq 1              ; byte count (MEMCPY) or tile count (P2D/PRETILED)
st_job_base_tile:   resq 1
st_job_dst_base:    resq 1
st_job_src_a:       resq 1
st_job_src_b:       resq 1
st_job_src_c:       resq 1
st_job_stride_a:    resq 1
st_job_stride_b:    resq 1
st_job_stride_c:    resq 1
st_job_m_tiles_loc: resd 1
st_job_n_sb_loc:    resd 1
st_job_row_base:    resd 1
st_job_is_i8:       resd 1
st_job_is_i8_sgn:   resd 1
st_job_shard_mode:  resd 1
st_job_rank:        resd 1
st_job_is_hf_vperm: resd 1
st_job_m_div3:      resd 1
st_job_m_div5:      resd 1
st_job_sb_div3:     resd 1
st_job_pt_kind:     resd 1              ; 1=vfp6 triplet, 2=i8 pair, 3=prepacked
st_job_plan:        resd 10             ; TilePlan (40 bytes) for ST_JOB_PRETILED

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

; void _st_advise_shard_seq(int32 fd [edi], void *base [rsi], uint64 size [rdx])
; Best-effort Linux sequential readahead hint on shard open (ignores errno).
_st_advise_shard_seq:
    mov     r8, rsi
    mov     r9, rdx
    xor     esi, esi                    ; offset = 0
    xor     edx, edx                    ; len = 0 (entire file)
    mov     r10d, ST_POSIX_FADV_SEQUENTIAL
    mov     eax, ST_SYS_fadvise64
    syscall
    mov     rdi, r8
    mov     rsi, r9
    mov     edx, ST_MADV_SEQUENTIAL
    mov     eax, ST_SYS_madvise
    syscall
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

; Strict parser for "__metadata__.i8g64_scale_shift":
;   rdi = NUL-terminated string -> eax: 1 ("1" / "1.0+"), 2 ("128" / "128.0+"), 0 (invalid)
_st_match_scale_shift:
    cmp     byte [rdi], '1'
    jne     .mss_bad
    movzx   eax, byte [rdi + 1]
    test    al, al
    jz      .mss_v1
    cmp     al, '.'
    je      .mss_v1_dot
    cmp     al, '2'
    jne     .mss_bad
    cmp     byte [rdi + 2], '8'
    jne     .mss_bad
    movzx   eax, byte [rdi + 3]
    test    al, al
    jz      .mss_v2
    cmp     al, '.'
    jne     .mss_bad
    lea     rcx, [rdi + 4]
    mov     edx, 2
    jmp     .mss_zeros
.mss_v1_dot:
    lea     rcx, [rdi + 2]
    mov     edx, 1
.mss_zeros:
    cmp     byte [rcx], '0'
    jne     .mss_bad
.mss_zlp:
    inc     rcx
    movzx   eax, byte [rcx]
    test    al, al
    jz      .mss_ret
    cmp     al, '0'
    je      .mss_zlp
.mss_bad:
    xor     eax, eax
    ret
.mss_v1:
    mov     eax, 1
    ret
.mss_v2:
    mov     eax, 2
    ret
.mss_ret:
    mov     eax, edx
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
    jz      .cl_i3g128
    mov     dword [rbx + TREC_ROLE], ST_ROLE_FULL
    mov     dword [rbx + TREC_QTYPE], QT_I8G64_RD32
    jmp     .cl_strip
.cl_i3g128:
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_i3g128]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_i4g64
    mov     dword [rbx + TREC_ROLE], ST_ROLE_FULL
    mov     dword [rbx + TREC_QTYPE], QT_I3G128_RD32
    jmp     .cl_strip
.cl_i4g64:
    lea     rdi, [rbx + TREC_NAME]
    lea     rsi, [rel s_suf_i4g64]
    call    _st_ends_with
    test    eax, eax
    jz      .cl_nosuf
    mov     dword [rbx + TREC_ROLE], ST_ROLE_FULL
    mov     dword [rbx + TREC_QTYPE], QT_I4G64_RD32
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
    jnz     .ps_meta_fmt
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_sc_shift]
    call    _st_streq
    test    eax, eax
    jnz     .ps_meta_shift
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_off_bin]
    call    _st_streq
    test    eax, eax
    jz      .ps_meta_skip_val
    cmp     byte [rbx], '"'
    jne     .ps_meta_ob_err
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .ps_err
    lea     rdi, [rel st_tmp_key]
    cmp     byte [rdi + 1], 0
    jne     .ps_meta_ob_err
    movzx   ecx, byte [rdi]
    mov     eax, 1
    cmp     cl, '0'
    je      .ps_meta_ob_set
    mov     eax, 2
    cmp     cl, '1'
    jne     .ps_meta_ob_err
.ps_meta_ob_set:
    mov     ecx, [rel st_meta_offbin_seen]
    test    ecx, ecx
    jz      .ps_meta_ob_ok
    cmp     ecx, eax
    jne     .ps_meta_ob_err
.ps_meta_ob_ok:
    mov     [rel st_meta_offbin_seen], eax
    cmp     eax, 2
    jne     .ps_meta_sep
    mov     dword [rel g_vfp6_i8g64_offset_bin], 1
    jmp     .ps_meta_sep
.ps_meta_ob_err:
    mov     dword [rel g_vfp6_meta_err], 3
    jmp     .ps_err
.ps_meta_shift:
    cmp     byte [rbx], '"'
    jne     .ps_meta_sh_err
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .ps_err
    lea     rdi, [rel st_tmp_key]
    call    _st_match_scale_shift
    test    eax, eax
    jz      .ps_meta_sh_err
    mov     ecx, [rel st_meta_shift_seen]
    test    ecx, ecx
    jz      .ps_meta_sh_ok
    cmp     ecx, eax
    jne     .ps_meta_sh_err
.ps_meta_sh_ok:
    mov     [rel st_meta_shift_seen], eax
    jmp     .ps_meta_sep
.ps_meta_sh_err:
    mov     dword [rel g_vfp6_meta_err], 2
    jmp     .ps_err
.ps_meta_fmt:
    cmp     byte [rbx], '"'
    jne     .ps_meta_fmt_err
    lea     rdi, [rel st_tmp_key]
    mov     esi, 256
    call    _json_str
    test    rax, rax
    js      .ps_err
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_vfp6_v1]
    call    _st_streq
    test    eax, eax
    jnz     .ps_meta_is_v1
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_vfp6_v2]
    call    _st_streq
    test    eax, eax
    jnz     .ps_meta_is_v2
    lea     rdi, [rel st_tmp_key]
    lea     rsi, [rel s_vfp6_v3]
    call    _st_streq
    test    eax, eax
    jz      .ps_meta_fmt_err
    mov     eax, [rel st_meta_fmt_seen]
    test    eax, eax
    jz      .ps_meta_v3_set
    cmp     eax, 3
    jne     .ps_meta_fmt_err
.ps_meta_v3_set:
    mov     dword [rel st_meta_fmt_seen], 3
    mov     dword [rel g_vfp6_v3], 1
    jmp     .ps_meta_sep
.ps_meta_is_v2:
    mov     eax, [rel st_meta_fmt_seen]
    test    eax, eax
    jz      .ps_meta_v2_set
    cmp     eax, 2
    jne     .ps_meta_fmt_err
.ps_meta_v2_set:
    mov     dword [rel st_meta_fmt_seen], 2
    mov     dword [rel g_vfp6_i8g64_v2], 1
    jmp     .ps_meta_sep
.ps_meta_is_v1:
    mov     eax, [rel st_meta_fmt_seen]
    test    eax, eax
    jz      .ps_meta_v1_set
    cmp     eax, 1
    jne     .ps_meta_fmt_err
.ps_meta_v1_set:
    mov     dword [rel st_meta_fmt_seen], 1
    mov     dword [rel g_vfp6_i8g64_v2], 0
    jmp     .ps_meta_sep
.ps_meta_fmt_err:
    mov     dword [rel g_vfp6_meta_err], 1
    jmp     .ps_err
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
    mov     eax, [rel st_cur_parse_shard]
    mov     [r13 + TREC_SHARD_IDX], eax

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
    mov     dword [rel g_vfp6_i8g64_offset_bin], 0
    mov     dword [rel g_vfp6_meta_err], 0
    mov     dword [rel g_vfp6_v3], 0
    mov     dword [rel st_meta_fmt_seen], 0
    mov     dword [rel st_meta_shift_seen], 0
    mov     dword [rel st_meta_offbin_seen], 0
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
    mov     edi, edx
    mov     rsi, rax
    mov     rdx, rcx
    call    _st_advise_shard_seq
    mov     dword [rel st_cur_parse_shard], 0
    mov     rdi, [rel st_shard_base + 0]
    mov     rsi, [rel st_shard_size + 0]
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

    mov     edi, edx
    mov     rsi, rax
    mov     rdx, rcx
    call    _st_advise_shard_seq

    mov     [rel st_cur_parse_shard], r13d
    lea     r8, [rel st_shard_base]
    mov     rdi, [r8 + r13*8]
    lea     r8, [rel st_shard_size]
    mov     rsi, [r8 + r13*8]
    call    _st_parse_shard
    test    rax, rax
    js      .ld_fail_close

    inc     r13d
    jmp     .ld_sh_lp

.ld_ok:
.ld_post_parse:
    ; Cross-key & cross-shard diamond-vfp6 metadata consistency validation (fail-closed)
    cmp     dword [rel st_meta_fmt_seen], 3
    je      .ld_chk_v3_meta
    cmp     dword [rel g_vfp6_i8g64_v2], 0
    jne     .ld_chk_v2_meta
    cmp     dword [rel st_meta_shift_seen], 2
    jne     .ld_chk_v1_ob
    mov     dword [rel g_vfp6_meta_err], 2
    jmp     .ld_fail_close
.ld_chk_v1_ob:
    cmp     dword [rel st_meta_offbin_seen], 2
    jne     .ld_meta_ok
    mov     dword [rel g_vfp6_meta_err], 3
    jmp     .ld_fail_close
.ld_chk_v2_meta:
    cmp     dword [rel st_meta_shift_seen], 1
    jne     .ld_meta_ok
    mov     dword [rel g_vfp6_meta_err], 2
    jmp     .ld_fail_close
.ld_chk_v3_meta:
    ; diamond-vfp6-v3 supports spliced i8g64 from either v2 (scale_shift=128.0) or v1 (1.0/omitted)
    cmp     dword [rel st_meta_shift_seen], 2
    jne     .ld_chk_v3_v1i8
    mov     dword [rel g_vfp6_i8g64_v2], 1
    jmp     .ld_meta_ok
.ld_chk_v3_v1i8:
    mov     dword [rel g_vfp6_i8g64_v2], 0
    cmp     dword [rel st_meta_offbin_seen], 2
    jne     .ld_meta_ok
    mov     dword [rel g_vfp6_meta_err], 3
    jmp     .ld_fail_close
.ld_meta_ok:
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
    mov     dword [rel g_vfp6_i8g64_v2], 0
    mov     dword [rel g_vfp6_i8g64_offset_bin], 0
    mov     dword [rel g_vfp6_v3], 0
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
    cmp     ecx, QT_I3G128_RD32
    je      .si_full_i3_sb
    cmp     ecx, QT_I4G64_RD32
    je      .si_full_i4_sb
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
    jmp     .si_apply_tp
.si_full_i3_sb:
    push    rax
    xor     edx, edx
    mov     r10d, 3200
    div     r10
    shl     rax, 5                      ; tiles * 32
    mov     r9, rax
    pop     rax
    jmp     .si_apply_tp
.si_full_i4_sb:
    push    rax
    xor     edx, edx
    mov     r10d, 4352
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

; ============================================================================
; 4b. Runtime AVX2 Detection, Fast Copy, Async NVC3B5 Ping-Pong Staging Ring,
;     Bounded Lookahead Readahead, and Zero-Libc SYS_clone + futex Worker Pool
; ============================================================================

; Internal: detect OS-enabled AVX2 via CPUID/XGETBV -> st_has_avx2 (0 or 1)
_st_detect_avx2:
    push    rbx
    mov     dword [rel st_has_avx2], 0
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .da_done
    mov     eax, 1
    cpuid
    and     ecx, 0x18000000             ; OSXSAVE (bit 27) | AVX (bit 28)
    cmp     ecx, 0x18000000
    jne     .da_done
    xor     ecx, ecx
    xgetbv
    and     eax, 6                      ; XMM (bit 1) | YMM (bit 2)
    cmp     eax, 6
    jne     .da_done
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, (1 << 5)               ; AVX2 (bit 5)
    jz      .da_done
    mov     dword [rel st_has_avx2], 1
.da_done:
    pop     rbx
    ret

; Internal: fast bit-exact memcpy(dst [rdi], src [rsi], len [rdx])
; Preserves all callee-saved GPRs plus r8..r11. Uses AVX2 if detected, else SSE2.
_st_fast_copy:
    test    rdx, rdx
    jz      .fc_ret
    cld
    cmp     dword [rel st_has_avx2], 0
    je      .fc_sse2
    cmp     rdx, 128
    jb      .fc_sse2
.fc_avx128:
    vmovdqu ymm0, [rsi + 0]
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    vmovdqu [rdi + 0], ymm0
    vmovdqu [rdi + 32], ymm1
    vmovdqu [rdi + 64], ymm2
    vmovdqu [rdi + 96], ymm3
    add     rsi, 128
    add     rdi, 128
    sub     rdx, 128
    cmp     rdx, 128
    jae     .fc_avx128
.fc_avx32_chk:
    cmp     rdx, 32
    jb      .fc_avx_end
    vmovdqu ymm0, [rsi]
    vmovdqu [rdi], ymm0
    add     rsi, 32
    add     rdi, 32
    sub     rdx, 32
    jmp     .fc_avx32_chk
.fc_avx_end:
    vzeroupper
    mov     rcx, rdx
    rep     movsb
    ret
.fc_sse2:
    cmp     rdx, 64
    jb      .fc_sse16_chk
.fc_sse64:
    movdqu  xmm0, [rsi + 0]
    movdqu  xmm1, [rsi + 16]
    movdqu  xmm2, [rsi + 32]
    movdqu  xmm3, [rsi + 48]
    movdqu  [rdi + 0], xmm0
    movdqu  [rdi + 16], xmm1
    movdqu  [rdi + 32], xmm2
    movdqu  [rdi + 48], xmm3
    add     rsi, 64
    add     rdi, 64
    sub     rdx, 64
    cmp     rdx, 64
    jae     .fc_sse64
.fc_sse16_chk:
    cmp     rdx, 16
    jb      .fc_tail
    movdqu  xmm0, [rsi]
    movdqu  [rdi], xmm0
    add     rsi, 16
    add     rdi, 16
    sub     rdx, 16
    jmp     .fc_sse16_chk
.fc_tail:
    mov     rcx, rdx
    rep     movsb
.fc_ret:
    ret

; Internal: probe weak NVRM async NVC3B5 symbols & GPU_INIT_PB_VA for n_ranks [edi]
_st_detect_async_dma:
    mov     dword [rel st_async_enabled], 0
    mov     rax, gpu_submit_copy
    test    rax, rax
    jz      .dad_done
    mov     rax, gpu_wait_u64
    test    rax, rax
    jz      .dad_done
    mov     rax, g_gpu
    test    rax, rax
    jz      .dad_done
    cmp     qword [rax + ST_GPU_INIT_PB_VA], 0
    je      .dad_done
    cmp     edi, 2
    jb      .dad_on
    mov     rax, g_gpu1
    test    rax, rax
    jz      .dad_done
    cmp     qword [rax + ST_GPU_INIT_PB_VA], 0
    je      .dad_done
.dad_on:
    mov     dword [rel st_async_enabled], 1
.dad_done:
    ret

; Internal: try allocating pinned sysmem staging ring (total [rdi], nslots [esi], slot_sz [rdx])
; Returns eax = 1 on success, 0 on failure.
_st_try_alloc_stage:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     ebx, esi
    mov     r13, rdx
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, r12
    mov     rsi, (ST_GPU_ALLOC_SYSMEM | ST_GPU_ALLOC_CPU | ST_GPU_ALLOC_LOW_VA | ST_GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .tas_fail
    mov     [rel st_stage_base_va], rax
    mov     [rel st_stage_alloc_sz], r12
    mov     [rel st_stage_slot_sz], r13
    mov     [rel st_stage_nslots], ebx
    lea     ecx, [ebx - 1]
    mov     [rel st_stage_mask], ecx
    mov     dword [rel st_stage_cur], 0
    mov     [rel st_stage_va], rax
    xor     ecx, ecx
    mov     rdx, rax
    lea     r8, [rel st_stage_slots]
    lea     r9, [rel st_stage_pend_r0]
    lea     r10, [rel st_stage_pend_r1]
.tas_fill:
    cmp     ecx, ST_MAX_STAGE_SLOTS
    jae     .tas_ok
    mov     qword [r9 + rcx*8], 0
    mov     qword [r10 + rcx*8], 0
    cmp     ecx, ebx
    jae     .tas_zero_slot
    mov     [r8 + rcx*8], rdx
    add     rdx, r13
    jmp     .tas_nxt
.tas_zero_slot:
    mov     qword [r8 + rcx*8], 0
.tas_nxt:
    inc     ecx
    jmp     .tas_fill
.tas_ok:
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.tas_fail:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: allocate largest safe ping-pong staging ring with fallback down to 1 x 4 MiB.
; Args: n_ranks [edi] -> rax = 0 OK, -1 OOM
_st_alloc_stage_ring:
    push    rbx
    mov     ebx, edi
    cmp     ebx, 2
    jb      .asr_2x16
    mov     rdi, (4 * ST_STAGE_SLOT_MAX)    ; 64 MiB: 4 x 16 MiB (2 slots/GPU)
    mov     esi, 4
    mov     rdx, ST_STAGE_SLOT_MAX
    call    _st_try_alloc_stage
    test    eax, eax
    jnz     .asr_ok
.asr_2x16:
    mov     rdi, (2 * ST_STAGE_SLOT_MAX)    ; 32 MiB: 2 x 16 MiB
    mov     esi, 2
    mov     rdx, ST_STAGE_SLOT_MAX
    call    _st_try_alloc_stage
    test    eax, eax
    jnz     .asr_ok
    mov     rdi, (16 << 20)                 ; 16 MiB: 2 x 8 MiB
    mov     esi, 2
    mov     rdx, (8 << 20)
    call    _st_try_alloc_stage
    test    eax, eax
    jnz     .asr_ok
    mov     rdi, (8 << 20)                  ; 8 MiB: 2 x 4 MiB
    mov     esi, 2
    mov     rdx, ST_STAGE_BYTES
    call    _st_try_alloc_stage
    test    eax, eax
    jnz     .asr_ok
    mov     rdi, ST_STAGE_BYTES             ; 4 MiB: 1 x 4 MiB (legacy fallback)
    mov     esi, 1
    mov     rdx, ST_STAGE_BYTES
    call    _st_try_alloc_stage
    test    eax, eax
    jnz     .asr_ok
    mov     rax, -1
    pop     rbx
    ret
.asr_ok:
    xor     eax, eax
    pop     rbx
    ret

; Internal: wait until staging slot [edi] has zero in-flight DMAs on both ranks -> 0 or -1
_st_stage_wait_slot:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    xor     r12d, r12d
    mov     r13, gpu_wait_u64
    lea     rcx, [rel st_stage_pend_r0]
    mov     rsi, [rcx + rbx*8]
    test    rsi, rsi
    jz      .sws_r1
    mov     qword [rcx + rbx*8], 0
    test    r13, r13
    jz      .sws_r1
    mov     rax, g_gpu
    mov     rdi, [rax + ST_GPU_INIT_PB_VA]
    add     rdi, ST_PB_SEM_OFF
    call    r13
    test    rax, rax
    jns     .sws_r1
    mov     r12d, 1
    mov     dword [rel st_dma_err], 1
.sws_r1:
    lea     rcx, [rel st_stage_pend_r1]
    mov     rsi, [rcx + rbx*8]
    test    rsi, rsi
    jz      .sws_done
    mov     qword [rcx + rbx*8], 0
    test    r13, r13
    jz      .sws_done
    mov     rax, g_gpu1
    mov     rdi, [rax + ST_GPU_INIT_PB_VA]
    add     rdi, ST_PB_SEM_OFF
    call    r13
    test    rax, rax
    jns     .sws_done
    mov     r12d, 1
    mov     dword [rel st_dma_err], 1
.sws_done:
    xor     eax, eax
    test    r12d, r12d
    jz      .sws_ret
    mov     rax, -1
.sws_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: drain every staging slot across all ranks before returning -> 0 or -1
_st_stage_drain_all:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
    xor     r12d, r12d
    mov     r13d, [rel st_stage_nslots]
.sda_lp:
    cmp     ebx, r13d
    jae     .sda_done
    mov     edi, ebx
    call    _st_stage_wait_slot
    test    rax, rax
    jns     .sda_nxt
    mov     r12d, 1
.sda_nxt:
    inc     ebx
    jmp     .sda_lp
.sda_done:
    xor     eax, eax
    test    r12d, r12d
    jz      .sda_ret
    mov     rax, -1
.sda_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: submit one H2D DMA for rank [edi], dst_va [rsi], src_va [rdx], nbytes [rcx], slot [r8d]
; Uses async NVC3B5 Copy Engine when enabled, else blocking gpu_dma_copy. Returns 0 or -1.
_st_stage_submit_one_rank:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    test    rcx, rcx
    jz      .sso_ok
    mov     ebx, edi                    ; rank
    cmp     dword [rel st_tp1_split], 0
    je      .sso_phys_ok
    xor     ebx, ebx                    ; single-card TP=1: all DMAs target physical GPU 0
.sso_phys_ok:
    mov     r12, rsi                    ; dst_va
    mov     r13, rdx                    ; src_va
    mov     r14, rcx                    ; nbytes
    mov     ebp, r8d                    ; slot_idx

    cmp     dword [rel st_async_enabled], 0
    jne     .sso_async
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    gpu_dma_copy
    test    rax, rax
    js      .sso_err
    jmp     .sso_ok

.sso_async:
    mov     rax, g_gpu_poisoned
    test    rax, rax
    jz      .sso_not_poison
    cmp     dword [rax], 0
    jne     .sso_err
.sso_not_poison:
    mov     r9, g_gpu
    mov     rax, g_gpu1
    test    ebx, ebx
    cmovnz  r9, rax
    mov     r8, [r9 + ST_GPU_INIT_PB_VA]
    lea     r10, [r8 + ST_PB_SEM_OFF]
    mov     eax, ebp
    shl     eax, 8                      ; * ST_PB_SLOT_STRIDE (0x100)
    lea     rdi, [r8 + rax + ST_PB_RING_OFF]
    inc     qword [r9 + ST_GPU_SEM_SEQ]
    mov     r11, [r9 + ST_GPU_SEM_SEQ]

    ; Exact 17-dword NVC3B5 1D pitch copy + NVC36F 64-bit WFI semaphore release
    mov     dword [rdi + 0], ST_NVM_HDR(4, ST_NVC3B5_OFFSET_IN_UPPER, 4)
    mov     rax, r13
    shr     rax, 32
    mov     [rdi + 4], eax              ; src_hi
    mov     [rdi + 8], r13d             ; src_lo
    mov     rax, r12
    shr     rax, 32
    mov     [rdi + 12], eax             ; dst_hi
    mov     [rdi + 16], r12d            ; dst_lo
    mov     dword [rdi + 20], ST_NVM_HDR(4, ST_NVC3B5_LINE_LENGTH_IN, 1)
    mov     [rdi + 24], r14d            ; size_bytes (<= 16 MiB)
    mov     dword [rdi + 28], ST_NVM_HDR(4, ST_NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 32], ST_NVC3B5_DMA_COPY_PITCH_NP
    mov     dword [rdi + 36], ST_NVM_HDR(0, ST_NVC36F_SEM_ADDR_LO, 5)
    mov     [rdi + 40], r10d            ; sem_lo
    mov     rax, r10
    shr     rax, 32
    mov     [rdi + 44], eax             ; sem_hi
    mov     [rdi + 48], r11d            ; payload_lo
    mov     rax, r11
    shr     rax, 32
    mov     [rdi + 52], eax             ; payload_hi
    mov     dword [rdi + 56], ST_NVC36F_SEM_EXEC_REL64
    mov     dword [rdi + 60], ST_NVM_HDR(0, ST_NVC36F_NON_STALL_INTR, 1)
    mov     dword [rdi + 64], 0

    mov     r12, rdi                    ; save pb_va
    mov     r13, r11                    ; save seq
    sfence
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, r12
    mov     esi, 17
    mov     rax, gpu_submit_copy
    call    rax

    test    ebx, ebx
    jnz     .sso_rec_r1
    lea     rcx, [rel st_stage_pend_r0]
    mov     [rcx + rbp*8], r13
    jmp     .sso_ok
.sso_rec_r1:
    lea     rcx, [rel st_stage_pend_r1]
    mov     [rcx + rbp*8], r13
.sso_ok:
    xor     eax, eax
    jmp     .sso_ret
.sso_err:
    mov     dword [rel st_dma_err], 1
    mov     rax, -1
.sso_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: flush active staging slot [st_stage_va..+rdx) to rank [edi] (or both ranks if
; st_bcast_active != 0), advance st_stage_cur, and wait until the NEXT slot is idle!
; Invariant: on return 0, [st_stage_va] is ALWAYS quiescent & safe for CPU writes.
_st_stage_flush_and_advance:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    test    rdx, rdx
    jz      .sfa_ok
    mov     ebp, edi                    ; rank
    mov     r12, rsi                    ; dst_va
    mov     r13, rdx                    ; nbytes
    mov     ebx, [rel st_stage_cur]     ; s
    lea     rcx, [rel st_stage_slots]
    mov     r14, [rcx + rbx*8]          ; src_va
    sfence

    cmp     dword [rel st_bcast_active], 0
    je      .sfa_single
    xor     edi, edi
    mov     rsi, r12
    mov     rdx, r14
    mov     rcx, r13
    mov     r8d, ebx
    call    _st_stage_submit_one_rank
    test    rax, rax
    js      .sfa_err
    mov     edi, 1
    mov     rsi, r12
    add     rsi, [rel st_bcast_delta]
    mov     rdx, r14
    mov     rcx, r13
    mov     r8d, ebx
    call    _st_stage_submit_one_rank
    test    rax, rax
    js      .sfa_err
    jmp     .sfa_adv
.sfa_single:
    mov     edi, ebp
    mov     rsi, r12
    mov     rdx, r14
    mov     rcx, r13
    mov     r8d, ebx
    call    _st_stage_submit_one_rank
    test    rax, rax
    js      .sfa_err
.sfa_adv:
    lea     eax, [ebx + 1]
    and     eax, [rel st_stage_mask]
    mov     [rel st_stage_cur], eax
    lea     rcx, [rel st_stage_slots]
    mov     rdx, [rcx + rax*8]
    mov     [rel st_stage_va], rdx
    mov     edi, eax
    call    _st_stage_wait_slot
    test    rax, rax
    js      .sfa_err
.sfa_ok:
    xor     eax, eax
    jmp     .sfa_ret
.sfa_err:
    mov     rax, -1
.sfa_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: bounded async POSIX_FADV_WILLNEED lookahead for st_order_tab[edi] (count esi)
; Caps each advisory window at ST_RA_MAX_BYTES (16 MiB) and never re-advises prior offsets.
_st_prefetch_order_entry:
    cmp     edi, esi
    jae     .poe_ret
    mov     eax, edi
    shl     rax, 5                      ; * ST_ORDER_STRIDE (32)
    lea     r8, [rel st_order_tab]
    add     r8, rax
    mov     ecx, [r8 + 0]               ; shard_idx
    cmp     ecx, [rel st_shard_cnt]
    jae     .poe_ret
    lea     r9, [rel st_shard_size]
    mov     r11, [r9 + rcx*8]           ; shard_size
    cmp     r11, ST_RA_MIN_SHARD
    jb      .poe_ret
    lea     r9, [rel st_shard_fd]
    mov     edi, [r9 + rcx*4]
    test    edi, edi
    js      .poe_ret
    mov     rsi, [r8 + 8]               ; file_off
    mov     rdx, [r8 + 16]              ; pref_bytes
    test    rdx, rdx
    jz      .poe_ret
    cmp     rsi, r11
    jae     .poe_ret
    mov     rax, ST_RA_MAX_BYTES
    cmp     rdx, rax
    cmova   rdx, rax
    lea     rax, [rsi + rdx]            ; end
    cmp     rax, r11
    cmova   rax, r11
    lea     r9, [rel st_shard_ra_end]
    mov     r10, [r9 + rcx*8]
    cmp     rax, r10
    jbe     .poe_ret
    cmp     rsi, r10
    jae     .poe_go
    mov     rsi, r10
.poe_go:
    mov     rdx, rax
    sub     rdx, rsi
    jz      .poe_ret
    mov     [r9 + rcx*8], rax
    mov     r10d, ST_POSIX_FADV_WILLNEED
    mov     eax, ST_SYS_fadvise64
    syscall
.poe_ret:
    ret

; Internal: query online CPU count clamped to [1, ST_MAX_WORKERS] via sched_getaffinity
_st_query_ncpus:
    sub     rsp, 136                    ; 128B cpu_set_t + 8B align
    cld
    mov     rdi, rsp
    xor     eax, eax
    mov     ecx, 16
    rep     stosq
    xor     edi, edi                    ; pid = 0 (self)
    mov     esi, 128
    mov     rdx, rsp
    mov     eax, ST_SYS_sched_getaffinity
    syscall
    cmp     rax, 0
    jle     .qnc_one
    cmp     rax, 128
    jbe     .qnc_cnt
    mov     eax, 128
.qnc_cnt:
    mov     r8d, eax
    xor     ecx, ecx
    xor     eax, eax
.qnc_byte:
    cmp     ecx, r8d
    jae     .qnc_clamp
    movzx   edx, byte [rsp + rcx]
.qnc_bit:
    test    edx, edx
    jz      .qnc_bnxt
    lea     esi, [edx - 1]
    and     edx, esi
    inc     eax
    jmp     .qnc_bit
.qnc_bnxt:
    inc     ecx
    jmp     .qnc_byte
.qnc_clamp:
    test    eax, eax
    jz      .qnc_one
    cmp     eax, ST_MAX_WORKERS
    jbe     .qnc_ret
    mov     eax, ST_MAX_WORKERS
    jmp     .qnc_ret
.qnc_one:
    mov     eax, 1
.qnc_ret:
    add     rsp, 136
    ret

; Internal: initialize transient SYS_clone + futex worker pool (graceful fallback on EAGAIN)
_st_pool_init:
    push    rbx
    push    r12
    push    r13
    mov     dword [rel st_pool_nthreads], 1
    mov     dword [rel st_pool_gen], 0
    mov     dword [rel st_pool_shutdown], 0
    mov     dword [rel st_pool_pending], 0
    xor     ecx, ecx
    lea     r8, [rel st_pool_stacks]
    lea     r9, [rel st_pool_ctid]
.pi_clr:
    cmp     ecx, ST_MAX_WORKERS
    jae     .pi_chk
    mov     qword [r8 + rcx*8], 0
    mov     dword [r9 + rcx*4], 0
    inc     ecx
    jmp     .pi_clr
.pi_chk:
    cmp     qword [rel st_total_up_bytes], ST_POOL_MIN_BYTES
    jb      .pi_done
    call    _st_query_ncpus
    cmp     eax, 1
    jbe     .pi_done
    mov     r12d, eax                   ; target total threads (2..ST_MAX_WORKERS)
    mov     r13d, 1                     ; worker tid = 1..r12d-1
.pi_sp:
    cmp     r13d, r12d
    jae     .pi_done
    xor     edi, edi
    mov     esi, ST_WORKER_STACK_SZ
    mov     edx, ST_PROT_RW
    mov     r10d, ST_MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, ST_SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .pi_done
    lea     rcx, [rel st_pool_stacks]
    mov     [rcx + r13*8], rax
    lea     rsi, [rax + ST_WORKER_STACK_SZ - 16]
    mov     [rsi], r13                  ; worker tid at [child_rsp]
    lea     r10, [rel st_pool_ctid]
    lea     r10, [r10 + r13*4]
    mov     dword [r10], 1              ; pre-arm before SYS_clone (kernel clears on SYS_exit!)
    mov     edi, ST_CLONE_FLAGS
    xor     edx, edx                    ; ptid = NULL
    xor     r8d, r8d                    ; tls = 0
    mov     eax, ST_SYS_clone
    syscall
    test    rax, rax
    jz      _st_pool_worker_entry
    js      .pi_sp_fail
    inc     r13d
    mov     [rel st_pool_nthreads], r13d
    jmp     .pi_sp
.pi_sp_fail:
    lea     r10, [rel st_pool_ctid]
    mov     dword [r10 + r13*4], 0
    lea     rcx, [rel st_pool_stacks]
    mov     rdi, [rcx + r13*8]
    mov     qword [rcx + r13*8], 0
    mov     esi, ST_WORKER_STACK_SZ
    mov     eax, ST_SYS_munmap
    syscall
.pi_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: deterministically stop, kernel-join (CLONE_CHILD_CLEARTID), and unmap worker stacks
_st_pool_destroy:
    push    rbx
    push    r12
    push    r13
    mov     r12d, [rel st_pool_nthreads]
    cmp     r12d, 1
    jbe     .pd_reset
    mov     dword [rel st_pool_shutdown], 1
    lock inc dword [rel st_pool_gen]
    lea     rdi, [rel st_pool_gen]
    mov     esi, ST_FUTEX_WAKE_PRIVATE
    mov     edx, ST_FUTEX_WAKE_ALL
    xor     r10d, r10d
    mov     eax, ST_SYS_futex
    syscall
    mov     ebx, 1
    lea     r13, [rel st_pool_ctid]
.pd_lp:
    cmp     ebx, r12d
    jae     .pd_reset
.pd_wait:
    mov     edx, [r13 + rbx*4]
    test    edx, edx
    jz      .pd_unmap
    lea     rdi, [r13 + rbx*4]
    mov     esi, ST_FUTEX_WAIT          ; kernel clears ctid with non-private FUTEX_WAKE!
    xor     r10d, r10d
    mov     eax, ST_SYS_futex
    syscall
    jmp     .pd_wait
.pd_unmap:
    lea     rcx, [rel st_pool_stacks]
    mov     rdi, [rcx + rbx*8]
    test    rdi, rdi
    jz      .pd_nxt
    mov     qword [rcx + rbx*8], 0
    mov     esi, ST_WORKER_STACK_SZ
    mov     eax, ST_SYS_munmap
    syscall
.pd_nxt:
    inc     ebx
    jmp     .pd_lp
.pd_reset:
    mov     dword [rel st_pool_nthreads], 1
    mov     dword [rel st_pool_shutdown], 0
    mov     dword [rel st_pool_pending], 0
    pop     r13
    pop     r12
    pop     rbx
    ret

; Child thread entry (never returns; exits via SYS_exit so kernel clears ctid + wakes parent)
_st_pool_worker_entry:
    pop     r12                         ; worker tid (1..ST_MAX_WORKERS-1)
    sub     rsp, 8                      ; 16-byte stack alignment before any System V call
    cld
    xor     r13d, r13d                  ; last_seen_gen = 0
.we_lp:
    mov     eax, [rel st_pool_gen]
    cmp     eax, r13d
    jne     .we_wake
    cmp     dword [rel st_pool_shutdown], 0
    jne     .we_exit
    lea     rdi, [rel st_pool_gen]
    mov     esi, ST_FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    mov     eax, ST_SYS_futex
    syscall
    jmp     .we_lp
.we_wake:
    mov     r13d, eax
    cmp     dword [rel st_pool_shutdown], 0
    jne     .we_exit
    mov     edi, r12d
    call    _st_exec_job_shard
    lock dec dword [rel st_pool_pending]
    jmp     .we_lp
.we_exit:
    xor     edi, edi
    mov     eax, ST_SYS_exit
    syscall

; Internal: execute current st_job slice for thread tid [edi]
_st_exec_job_shard:
    mov     r8d, edi                    ; tid
    mov     r9d, [rel st_pool_nthreads]
    mov     r10, [rel st_job_count]
    test    r10, r10
    jz      .ejs_ret
    cmp     r9d, 1
    ja      .ejs_split
    xor     edi, edi
    mov     rsi, r10
    jmp     .ejs_disp
.ejs_split:
    mov     ecx, [rel st_job_kind]
    cmp     ecx, ST_JOB_MEMCPY
    je      .ejs_split_copy
    ; Exact balanced partition of [0, count) across r9d threads
    mov     rax, r10
    xor     edx, edx
    div     r9                          ; rax = base, rdx = rem
    mov     rdi, r8
    imul    rdi, rax
    mov     rcx, r8
    cmp     rcx, rdx
    cmova   rcx, rdx
    add     rdi, rcx                    ; t_start
    lea     rsi, [rdi + rax]
    cmp     r8, rdx
    jae     .ejs_disp
    inc     rsi                         ; t_end
    jmp     .ejs_disp
.ejs_split_copy:
    ; Monotonic 64B-aligned interior cuts eliminate cache-line false sharing
    xor     edi, edi
    test    r8d, r8d
    jz      .ejs_sc_end
    mov     rax, r10
    mul     r8
    div     r9
    and     rax, -64
    mov     rdi, rax
.ejs_sc_end:
    lea     ecx, [r8d + 1]
    cmp     ecx, r9d
    jb      .ejs_sc_mid
    mov     rsi, r10
    jmp     .ejs_disp
.ejs_sc_mid:
    mov     rax, r10
    mul     rcx
    div     r9
    and     rax, -64
    mov     rsi, rax
.ejs_disp:
    cmp     rdi, rsi
    jae     .ejs_ret
    mov     eax, [rel st_job_kind]
    cmp     eax, ST_JOB_MEMCPY
    je      .ejs_do_copy
    cmp     eax, ST_JOB_P2D
    je      _st_p2d_worker
    cmp     eax, ST_JOB_PRETILED
    je      _st_pretiled_worker
.ejs_ret:
    ret
.ejs_do_copy:
    mov     rdx, rsi
    sub     rdx, rdi
    mov     rax, rdi
    mov     rdi, [rel st_job_dst_base]
    add     rdi, rax
    mov     rsi, [rel st_job_src_a]
    add     rsi, rax
    jmp     _st_fast_copy

; Internal: dispatch st_job (kind [edi], count [rsi], min_par [rdx]) and join batch barrier
_st_pool_run:
    mov     [rel st_job_kind], edi
    mov     [rel st_job_count], rsi
    test    rsi, rsi
    jz      .pr_ret
    mov     eax, [rel st_pool_nthreads]
    cmp     eax, 1
    jbe     .pr_single
    cmp     rsi, rdx
    jb      .pr_single
    dec     eax
    mov     [rel st_pool_pending], eax
    lock inc dword [rel st_pool_gen]
    lea     rdi, [rel st_pool_gen]
    mov     esi, ST_FUTEX_WAKE_PRIVATE
    mov     edx, ST_FUTEX_WAKE_ALL
    xor     r10d, r10d
    mov     eax, ST_SYS_futex
    syscall
    xor     edi, edi                    ; main thread runs shard 0
    call    _st_exec_job_shard
.pr_spin:
    cmp     dword [rel st_pool_pending], 0
    je      .pr_fence
    pause
    jmp     .pr_spin
.pr_fence:
    lfence
.pr_ret:
    ret
.pr_single:
    xor     edi, edi
    mov     rsi, [rel st_job_count]
    mov     eax, [rel st_job_kind]
    cmp     eax, ST_JOB_MEMCPY
    je      .pr_s_copy
    cmp     eax, ST_JOB_P2D
    je      _st_p2d_worker
    cmp     eax, ST_JOB_PRETILED
    je      _st_pretiled_worker
    ret
.pr_s_copy:
    mov     rdi, [rel st_job_dst_base]
    mov     rsi, [rel st_job_src_a]
    mov     rdx, [rel st_job_count]
    jmp     _st_fast_copy

; Internal: parallel/SIMD worker for pre-tiled / pre-packed TilePlan slice [rdi..rsi)
_st_pretiled_worker:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes (48) + ret (8) + 56 = 112 (16B aligned)
    mov     rax, rsi
    sub     rax, rdi
    jz      .ptw_done
    mov     [rsp + 0], rax              ; rem_tiles
    mov     ecx, [rel st_job_tile_bytes]
    mov     [rsp + 48], ecx
    mov     rax, rdi
    imul    rax, rcx
    add     rax, [rel st_job_dst_base]
    mov     [rsp + 8], rax              ; dst_ptr

    ; Decompose t = base_tile + t_start into (bg, bi, sg, si)
    mov     rax, [rel st_job_base_tile]
    add     rax, rdi
    lea     r15, [rel st_job_plan]
    xor     edx, edx
    mov     ecx, [r15 + 32]             ; sg_len
    div     rcx
    mov     [rsp + 28], edx             ; si
    xor     edx, edx
    mov     ecx, [r15 + 20]             ; n_sg
    div     rcx
    mov     [rsp + 24], edx             ; sg
    xor     edx, edx
    mov     ecx, [r15 + 12]             ; bg_len
    div     rcx
    mov     [rsp + 20], edx             ; bi
    mov     [rsp + 16], eax             ; bg

    mov     r12, [rel st_job_src_a]
    mov     r13, [rel st_job_src_b]
    mov     r14, [rel st_job_src_c]
    mov     ebp, [rel st_job_pt_kind]

.ptw_lp:
    ; cur_bm = bg * bg_stride + bg_off + bi * bm_inc
    mov     eax, [rsp + 16]
    imul    eax, [r15 + 4]
    add     eax, [r15 + 8]
    mov     ecx, [rsp + 20]
    imul    ecx, [r15 + 16]
    add     eax, ecx
    ; sb = sg * sg_stride + sg_off + si
    mov     ecx, [rsp + 24]
    imul    ecx, [r15 + 24]
    add     ecx, [r15 + 28]
    add     ecx, [rsp + 28]
    mov     ebx, [r15 + 36]             ; full_nsb
    imul    rax, rbx
    add     rax, rcx
    mov     rbx, rax                    ; 64-bit tile_idx

    mov     rdi, [rsp + 8]
    cmp     ebp, 1
    je      .ptw_vfp6
    cmp     ebp, 2
    je      .ptw_i8

    ; Kind 3: pre-packed .vfp6 (6400 B) or .i8g64 (8448 B)
    mov     edx, [rsp + 48]
    mov     rax, rbx
    imul    rax, rdx
    lea     rsi, [r12 + rax]
    call    _st_fast_copy
    jmp     .ptw_adv

.ptw_vfp6:
    ; 8 sub-blocks of (512B lo4 + 256B hi2) + 256B scales = 6,400 B
    mov     rax, rbx
    shl     rax, 12
    lea     r8, [r12 + rax]             ; lo4 ptr
    mov     rax, rbx
    shl     rax, 11
    lea     r9, [r13 + rax]             ; hi2 ptr
    xor     r10d, r10d
.ptw_vsub:
    mov     rsi, r8
    mov     edx, 512
    call    _st_fast_copy
    add     r8, 512
    mov     rsi, r9
    mov     edx, 256
    call    _st_fast_copy
    add     r9, 256
    inc     r10d
    cmp     r10d, 8
    jb      .ptw_vsub
    mov     rax, rbx
    shl     rax, 8
    lea     rsi, [r14 + rax]
    mov     edx, 256
    call    _st_fast_copy
    jmp     .ptw_adv

.ptw_i8:
    ; 8192 B q8 + 256 B scales = 8,448 B
    mov     rax, rbx
    shl     rax, 13
    lea     rsi, [r12 + rax]
    mov     edx, 8192
    call    _st_fast_copy
    mov     rax, rbx
    shl     rax, 8
    lea     rsi, [r14 + rax]
    mov     edx, 256
    call    _st_fast_copy

.ptw_adv:
    mov     eax, [rsp + 48]
    add     [rsp + 8], rax
    dec     qword [rsp + 0]
    jz      .ptw_done
    mov     eax, [rsp + 28]
    inc     eax
    cmp     eax, [r15 + 32]
    jb      .ptw_set_si
    mov     dword [rsp + 28], 0
    mov     eax, [rsp + 24]
    inc     eax
    cmp     eax, [r15 + 20]
    jb      .ptw_set_sg
    mov     dword [rsp + 24], 0
    mov     eax, [rsp + 20]
    inc     eax
    cmp     eax, [r15 + 12]
    jb      .ptw_set_bi
    mov     dword [rsp + 20], 0
    inc     dword [rsp + 16]
    jmp     .ptw_lp
.ptw_set_bi:
    mov     [rsp + 20], eax
    jmp     .ptw_lp
.ptw_set_sg:
    mov     [rsp + 24], eax
    jmp     .ptw_lp
.ptw_set_si:
    mov     [rsp + 28], eax
    jmp     .ptw_lp
.ptw_done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: stream raw host buffer [rsi..rsi+rdx) to GPU dst_va [rdi] for rank [ecx]
; Uses active ping-pong staging ring (up to 16 MiB/chunk) + parallel AVX2/SSE2 copy!
; Returns 0 on success, -1 on DMA error.
_st_dma_stream:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi                    ; gpu_dst
    mov     r12, rsi                    ; host_src
    mov     r13, rdx                    ; rem
    mov     ebp, ecx                    ; rank
.ds_lp:
    test    r13, r13
    jz      .ds_ok
    mov     r14, r13
    mov     rax, [rel st_stage_slot_sz]
    cmp     r14, rax
    cmova   r14, rax
    mov     rax, [rel st_stage_va]
    mov     [rel st_job_dst_base], rax
    mov     [rel st_job_src_a], r12
    mov     edi, ST_JOB_MEMCPY
    mov     rsi, r14
    mov     edx, ST_PAR_COPY_MIN
    call    _st_pool_run
    mov     edi, ebp
    mov     rsi, rbx
    mov     rdx, r14
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .ds_err
    add     rbx, r14
    add     r12, r14
    sub     r13, r14
    jmp     .ds_lp
.ds_ok:
    xor     eax, eax
    jmp     .ds_ret
.ds_err:
    mov     rax, -1
.ds_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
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

    ; Pre-assigned GSLOT lookup (allocated in exact canonical order in Pass 1b!)
    cmp     dword [rel g_embed_host], 0
    je      .uo_load_gslot
    cmp     dword [rsp + 4], 64
    jne     .uo_load_gslot
    cmp     dword [rsp + 8], GL_EMBD
    jne     .uo_load_gslot
    cmp     dword [rsp + 0], 0
    jne     .uo_ok                      ; rank 1 shares rank 0's pinned host embedding!
.uo_load_gslot:
    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    mov     edx, [rsp + 8]
    call    _st_gslot_ptr
    mov     [rsp + 32], rax
    mov     rcx, [rax + GSLOT_VA]
    test    rcx, rcx
    jz      .uo_err
    mov     [rsp + 24], rcx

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

    ; If pre-packed .vfp6/.i8g64/.i3g128/.i4g64 with 2D+ shape [M_tiles, n_sb, ...], route through tile planner!
    mov     eax, [rsp + 48]
    cmp     eax, QT_VFP6_RD32
    je      .uo_prepacked_chk
    cmp     eax, QT_I8G64_RD32
    je      .uo_prepacked_chk
    cmp     eax, QT_I3G128_RD32
    je      .uo_prepacked_chk
    cmp     eax, QT_I4G64_RD32
    je      .uo_prepacked_chk
    jmp     .uo_raw_std

.uo_prepacked_chk:
    mov     eax, [rsp + 48]
    cmp     eax, QT_I3G128_RD32
    je      .uo_pp_v3_i3
    cmp     eax, QT_I4G64_RD32
    je      .uo_pp_v3_i4
    cmp     dword [rdx + TREC_NDIM], 2
    jb      .uo_raw_std
    mov     r10d, 6400
    cmp     eax, QT_VFP6_RD32
    je      .uo_pp_szok
    mov     r10d, 8448
    jmp     .uo_pp_szok
.uo_pp_v3_i3:
    mov     r10d, 3200
    jmp     .uo_pp_v3_chk
.uo_pp_v3_i4:
    mov     r10d, 4352
.uo_pp_v3_chk:
    cmp     dword [rdx + TREC_DTYPE], ST_DT_U8
    jne     .uo_err
    cmp     dword [rdx + TREC_NDIM], 3
    jne     .uo_err
    cmp     [rdx + TREC_SHAPE + 8], r10d
    jne     .uo_err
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
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 24]
    mov     rdx, r12
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
    jmp     .uo_ok

.uo_raw_plus1:
    mov     rsi, [rdx + TREC_DATA]
    mov     r12, [rdx + TREC_NBYTES]
    cmp     r12, [rel st_stage_slot_sz]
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
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 24]
    mov     rdx, r12
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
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
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 24]
    lea     edx, [r10d * 4]
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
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
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 24]
    mov     edx, 81920
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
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
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 24]
    lea     edx, [ebx * 4]
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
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
    cmp     r12, [rel st_stage_slot_sz]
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
    mov     rdx, r14
    call    _st_fast_copy
    inc     r10d
    jmp     .uo_hfrvp_lp
.uo_hfrvp_dma:
    mov     edi, [rsp + 0]
    mov     rsi, [rsp + 24]
    mov     rdx, r12
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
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
    mov     ecx, [rsp + 0]
    call    _st_dma_stream
    test    rax, rax
    js      .uo_err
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
    mov     ecx, [rsp + 0]
    call    _st_dma_stream
    test    rax, rax
    js      .uo_err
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
    cmp     rax, [rel st_stage_slot_sz]
    jbe     .uo_cvp_cp
    test    r8, r8
    jz      .uo_cvp_big_row
    mov     [rsp + 72], r8
    mov     edi, [rsp + 0]
    mov     rsi, rbx
    mov     rdx, r8
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
    add     rbx, [rsp + 72]
    xor     r8, r8
    cmp     r12, [rel st_stage_slot_sz]
    ja      .uo_cvp_big_row
.uo_cvp_cp:
    mov     rdi, [rel st_stage_va]
    add     rdi, r8
    mov     rsi, rbp
    mov     rdx, r15
    call    _st_fast_copy
    lea     rsi, [rbp + r15*2]
    mov     rdx, r15
    call    _st_fast_copy
    lea     rsi, [rbp + r15*4]
    mov     rdx, r15
    call    _st_fast_copy
    add     r8, r12
    add     rbp, r14
    dec     r13d
    jmp     .uo_cvp_lp
.uo_cvp_big_row:
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r15
    mov     ecx, [rsp + 0]
    call    _st_dma_stream
    test    rax, rax
    js      .uo_err
    add     rbx, r15
    mov     rdi, rbx
    lea     rsi, [rbp + r15*2]
    mov     rdx, r15
    mov     ecx, [rsp + 0]
    call    _st_dma_stream
    test    rax, rax
    js      .uo_err
    add     rbx, r15
    mov     rdi, rbx
    lea     rsi, [rbp + r15*4]
    mov     rdx, r15
    mov     ecx, [rsp + 0]
    call    _st_dma_stream
    test    rax, rax
    js      .uo_err
    add     rbx, r15
    add     rbp, r14
    dec     r13d
    xor     r8, r8
    jmp     .uo_cvp_lp
.uo_cvp_flush:
    test    r8, r8
    jz      .uo_ok
    mov     edi, [rsp + 0]
    mov     rsi, rbx
    mov     rdx, r8
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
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
    ; Batch col-half rows into active staging slot if half_row_bytes <= st_stage_slot_sz
    cmp     r15, [rel st_stage_slot_sz]
    ja      .uo_col_big_lp
    xor     r8, r8                      ; stage_off
    cld
.uo_col_bat_lp:
    test    r13d, r13d
    jz      .uo_col_bat_flush
    lea     rax, [r8 + r15]
    cmp     rax, [rel st_stage_slot_sz]
    jbe     .uo_col_bat_cp
    mov     [rsp + 72], r8
    mov     edi, [rsp + 0]
    mov     rsi, rbx
    mov     rdx, r8
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
    add     rbx, [rsp + 72]
    xor     r8, r8
.uo_col_bat_cp:
    mov     rdi, [rel st_stage_va]
    add     rdi, r8
    mov     rsi, rbp
    mov     rdx, r15
    call    _st_fast_copy
    add     r8, r15
    add     rbp, r14
    dec     r13d
    jmp     .uo_col_bat_lp
.uo_col_bat_flush:
    test    r8, r8
    jz      .uo_ok
    mov     edi, [rsp + 0]
    mov     rsi, rbx
    mov     rdx, r8
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
    jmp     .uo_ok

.uo_col_big_lp:
    test    r13d, r13d
    jz      .uo_ok
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r15
    mov     ecx, [rsp + 0]
    call    _st_dma_stream
    test    rax, rax
    js      .uo_err
    add     rbx, r15
    add     rbp, r14
    dec     r13d
    jmp     .uo_col_big_lp

.uo_raw_go_direct:
    mov     rsi, [rdx + TREC_DATA]
.uo_raw_go:
    mov     rdi, [rsp + 24]
    mov     rdx, [rsp + 16]
    mov     ecx, [rsp + 0]
    call    _st_dma_stream
    test    rax, rax
    js      .uo_err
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
    test    rax, rax
    js      .uo_err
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
    test    rax, rax
    js      .uo_err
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
    ; Unified Async Ping-Pong & Parallel Tile Uploader (Kind 1 VFP6 / Kind 2 I8 / Kind 3 Pre-Packed)
    ; Packs up to st_stage_slot_sz / tile_bytes tiles in parallel across workers, then
    ; submits async NVC3B5 H2D DMA and advances immediately to the next idle slot!
    ; ========================================================================
.uo_tile_run:
    mov     eax, [rsp + 80 + 0]         ; n_bg
    mov     ecx, [rsp + 80 + 12]        ; bg_len
    imul    rax, rcx
    mov     ecx, [rsp + 80 + 20]        ; n_sg
    imul    rax, rcx
    mov     ecx, [rsp + 80 + 32]        ; sg_len
    imul    rax, rcx
    test    rax, rax
    jz      .uo_ok
    mov     r12, rax                    ; total_tiles

    mov     eax, [rsp + 140]            ; tile_bytes
    mov     [rel st_job_tile_bytes], eax
    mov     ecx, [rsp + 44]
    mov     [rel st_job_pt_kind], ecx
    mov     rcx, [rsp + 144]
    mov     [rel st_job_src_a], rcx
    mov     rcx, [rsp + 152]
    mov     [rel st_job_src_b], rcx
    mov     rcx, [rsp + 160]
    mov     [rel st_job_src_c], rcx
    cld
    lea     rsi, [rsp + 80]
    lea     rdi, [rel st_job_plan]
    mov     ecx, 10
    rep     movsd

    mov     rax, [rel st_stage_slot_sz]
    xor     edx, edx
    mov     ecx, [rsp + 140]
    div     rcx
    test    rax, rax
    jz      .uo_err
    mov     r13, rax                    ; max_tiles_per_slot
    xor     r14, r14                    ; t_cur = 0
    mov     rbx, [rsp + 24]             ; cur_gpu_va
.uo_tr_lp:
    cmp     r14, r12
    jae     .uo_ok
    mov     r15, r12
    sub     r15, r14
    cmp     r15, r13
    cmova   r15, r13                    ; batch_tiles
    mov     [rel st_job_base_tile], r14
    mov     rax, [rel st_stage_va]
    mov     [rel st_job_dst_base], rax
    mov     edi, ST_JOB_PRETILED
    mov     rsi, r15
    mov     edx, ST_PAR_TILE_MIN
    call    _st_pool_run
    mov     eax, [rsp + 140]
    imul    rax, r15                    ; batch_bytes
    mov     [rsp + 72], rax
    mov     edi, [rsp + 0]
    mov     rsi, rbx
    mov     rdx, rax
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .uo_err
    add     rbx, [rsp + 72]
    add     r14, r15
    jmp     .uo_tr_lp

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

; Internal: eax = 1 iff (lay [edi], slot [esi]) is replicated SH_FULL without rank-dependent TFLAG_NEG_EXP
; Preserves rdi, rsi, rbx, rbp, r12..r15.
_st_is_shared_full:
    call    _st_slot_shard_mode
    cmp     eax, SH_FULL
    jne     .isf_no
    mov     eax, edi
    shl     eax, 4
    add     eax, esi
    imul    eax, eax, 5
    lea     rcx, [rel st_slot_map]
    mov     eax, [rcx + rax*4 + ST_ROLE_FULL * 4]
    test    eax, eax
    js      .isf_yes
    shl     rax, 8
    lea     rcx, [rel st_tensors]
    test    dword [rcx + rax + TREC_FLAGS], TFLAG_NEG_EXP
    jnz     .isf_no
.isf_yes:
    mov     eax, 1
    ret
.isf_no:
    xor     eax, eax
    ret

; Internal: eax = 1 if qtype [edi] is supported natively without G_WF16_VA DQ in emit_dq_and_gemm
_st_qt_fused_single:
    cmp     edi, QT_VFP6_RD32
    je      .qfs_yes
    cmp     edi, QT_I3G128_RD32
    je      .qfs_yes
    cmp     edi, QT_I8G64_RD32
    je      .qfs_yes
    cmp     edi, QT_F16
    je      .qfs_yes
    xor     eax, eax
    ret
.qfs_yes:
    mov     eax, 1
    ret

; Internal: eax = 1 if homogeneous pair (q0 [edi], q1 [esi]) needs ZERO G_WF16_VA prefill DQ
_st_qt_fused_pair:
    cmp     edi, esi
    jne     .qfp_no
    cmp     edi, QT_VFP6_RD32
    je      .qfp_yes
    cmp     edi, QT_I3G128_RD32
    je      .qfp_yes
    cmp     edi, QT_F16
    je      .qfp_yes
.qfp_no:
    xor     eax, eax
    ret
.qfp_yes:
    mov     eax, 1
    ret

; ============================================================================
; PUBLIC: uint32 st_vfp6_needs_wf16_dq(void)
;   Returns 0 iff every parsed layer's prefill projections hit native fused
;   HMMA.884 kernels (allowing G_WF16_VA to shrink from 176 MiB to 1 MiB in TP=1).
;   Returns 1 conservatively if any layer needs fallback FP16 dequant scratch.
; ============================================================================
st_vfp6_needs_wf16_dq:
    push    rbx
    push    rbp
    push    r12
    xor     r12d, r12d                  ; lay = 0..63
.nwd_lay:
    cmp     r12d, 64
    jae     .nwd_zero
    mov     edi, r12d
    mov     esi, SL_FFN_GATE
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     ebx, ecx
    mov     edi, r12d
    mov     esi, SL_FFN_UP
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     edi, ebx
    mov     esi, ecx
    call    _st_qt_fused_pair
    test    eax, eax
    jz      .nwd_one
    mov     edi, r12d
    mov     esi, SL_FFN_DOWN
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     edi, ecx
    call    _st_qt_fused_single
    test    eax, eax
    jz      .nwd_one

    mov     eax, r12d
    and     eax, 3
    cmp     eax, 3
    je      .nwd_att
    mov     edi, r12d
    mov     esi, SL_GDN_QKV
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     ebx, ecx
    mov     edi, r12d
    mov     esi, SL_GDN_GATE
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     edi, ebx
    mov     esi, ecx
    call    _st_qt_fused_pair
    test    eax, eax
    jz      .nwd_one
    mov     edi, r12d
    mov     esi, SL_GDN_OUT
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     edi, ecx
    call    _st_qt_fused_single
    test    eax, eax
    jz      .nwd_one
    jmp     .nwd_nxt
.nwd_att:
    mov     edi, r12d
    mov     esi, SL_ATT_Q
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     ebx, ecx
    mov     edi, r12d
    mov     esi, SL_ATT_K
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     ebp, ecx
    mov     edi, r12d
    mov     esi, SL_ATT_V
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    cmp     ebx, ebp
    jne     .nwd_one
    mov     edi, ebx
    mov     esi, ecx
    call    _st_qt_fused_pair
    test    eax, eax
    jz      .nwd_one
    mov     edi, r12d
    mov     esi, SL_ATT_O
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .nwd_one
    mov     edi, ecx
    call    _st_qt_fused_single
    test    eax, eax
    jz      .nwd_one
.nwd_nxt:
    inc     r12d
    jmp     .nwd_lay
.nwd_zero:
    xor     eax, eax
    pop     r12
    pop     rbp
    pop     rbx
    ret
.nwd_one:
    mov     eax, 1
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; PUBLIC: int64 st_vfp6_upload_tp1_split(void)
;   Uploads both logical TP=2 weight halves (st_gpu_*[0] and st_gpu_*[1])
;   exclusively onto physical GPU 0 (never touches GPU 1 / g_gpu1), sharing
;   replicated SH_FULL tensors once (+0 B weight duplication vs full model).
;   Preserves independent GDN ALPHA+BETA contiguity per half. Returns 0 or -1.
; ============================================================================
st_vfp6_upload_tp1_split:
    mov     dword [rel st_tp1_split], 1
    mov     edi, 2
    jmp     _st_upload_common

; ============================================================================
;   Pre-sizes exact HBM2 slabs, allocates per-GPU VRAM, interleaves & uploads
;   all parsed V100-FP6 / INT8-g64 / FP16 / FP32 / perm_to_vocab tensors.
;   Returns 0 on success, -1 on error.
; ============================================================================
st_vfp6_upload_tp2:
    mov     dword [rel st_tp1_split], 0
_st_upload_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes (48) + ret (8) + 40 = 96 (16B aligned)
    mov     r12d, edi                   ; n_ranks (1 or 2)
    mov     dword [rel st_stage_nslots], 0
    mov     dword [rel st_pool_nthreads], 1
    mov     dword [rel st_bcast_active], 0
    mov     dword [rel st_dma_err], 0
    mov     dword [rel st_order_cnt], 0
    mov     qword [rel st_total_up_bytes], 0
    cmp     r12d, 1
    jb      .up_err_early
    cmp     r12d, 2
    ja      .up_err_early

    ; Zero GPU weight tables, per-shard readahead cursors & allocator state
    cld
    lea     rdi, [rel st_gpu_embd]
    xor     eax, eax
    mov     ecx, (4 * 2 * GSLOT_SIZE + 2 * 64 * GLAYER_STRIDE) / 8
    rep     stosq
    lea     rdi, [rel st_shard_ra_end]
    mov     ecx, ST_MAX_SHARDS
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

    ; Probe CPU AVX2 support and optional weak async NVC3B5 Copy Engine hooks
    call    _st_detect_avx2
    mov     edi, r12d
    cmp     dword [rel st_tp1_split], 0
    je      .up_da_go
    mov     edi, 1
.up_da_go:
    call    _st_detect_async_dma

    ; Allocate shared multi-slot ping-pong H2D staging ring (up to 4 x 16 MiB, fallback 1 x 4 MiB)
    mov     edi, r12d
    cmp     dword [rel st_tp1_split], 0
    je      .up_sr_go
    mov     edi, 1
.up_sr_go:
    call    _st_alloc_stage_ring
    test    rax, rax
    js      .up_err

    ; Pass 0: Exact dry-run pre-sum across layers (0..63) and globals (64)
    ; In st_tp1_split mode, pre-sum logical half 0 (all slots) then half 1 (sharded slots only)
    ; so GDN ALPHA+BETA contiguity is preserved independently for both halves on GPU 0.
    xor     ebx, ebx                    ; tp1_pass = 0 (always), 1 (only if st_tp1_split != 0)
.up_ps_pass:
    xor     r13d, r13d
.up_ps_lay:
    cmp     r13d, 65
    jae     .up_ps_pass_nxt
    xor     r14d, r14d
    mov     r15d, 16
    cmp     r13d, 64
    jne     .up_ps_sl
    mov     r15d, 4
.up_ps_sl:
    cmp     r14d, r15d
    jae     .up_ps_lnxt
    test    ebx, ebx
    jz      .up_ps_chk_eh
    mov     edi, r13d
    mov     esi, r14d
    call    _st_is_shared_full
    test    eax, eax
    jnz     .up_ps_snxt
.up_ps_chk_eh:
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
.up_ps_pass_nxt:
    cmp     dword [rel st_tp1_split], 0
    je      .up_ps_fin
    inc     ebx
    cmp     ebx, 2
    jb      .up_ps_pass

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

    ; Pass 1a: Allocate exact HBM2 slabs on ALL physical ranks first (GPU 0 only in st_tp1_split!)
.up_alloc_ranks:
    mov     eax, r12d
    cmp     dword [rel st_tp1_split], 0
    je      .up_ar_cnt
    mov     eax, 1
.up_ar_cnt:
    mov     [rsp + 24], eax
    xor     ebx, ebx
.up_rk_lp:
    cmp     ebx, [rsp + 24]
    jae     .up_assign_slots
    mov     edi, ebx
    call    gpu_set_active

    xor     ebp, ebp
.up_sb_lp:
    cmp     rbp, [rel st_slab_cnt]
    jae     .up_rk_nxt
    lea     r8, [rel st_slab_sz]
    mov     rdi, [r8 + rbp*8]
    xor     esi, esi
    lea     rax, [rel g_peer_enabled]
    test    rax, rax
    jz      .up_sb_go
    cmp     dword [rax], 0
    je      .up_sb_go
    lea     rax, [rel g_ssj_enabled]
    test    rax, rax
    jz      .up_sb_chk_ss
    cmp     dword [rax], 0
    jne     .up_sb_peer
.up_sb_chk_ss:
    lea     rax, [rel g_spec_sass_enabled]
    test    rax, rax
    jz      .up_sb_go
    cmp     dword [rax], 0
    je      .up_sb_go
.up_sb_peer:
    mov     esi, ST_GPU_ALLOC_PEER
.up_sb_go:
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
.up_rk_nxt:
    inc     ebx
    jmp     .up_rk_lp

    ; Pass 1b: Pre-assign every GSLOT in exact canonical (lay=0..64, slot=0..15) order
    ; so GSLOT_VA / GSLOT_QTYPE / GSLOT_SB & GDN ALPHA+BETA contiguity are 100% identical!
    ; Also build st_order_tab for ascending (shard_idx, file_off) sequential NVMe access.
.up_assign_slots:
    cmp     dword [rel st_tp1_split], 0
    jne     .up_as_tp1_start
    xor     r13d, r13d                  ; lay = 0..64
.up_as_lay:
    cmp     r13d, 65
    jae     .up_sort_order
    xor     r14d, r14d                  ; slot = 0..(15|3)
    mov     r15d, 16
    cmp     r13d, 64
    jne     .up_as_sl
    mov     r15d, 4
.up_as_sl:
    cmp     r14d, r15d
    jae     .up_as_lnxt
    mov     edi, r13d
    mov     esi, r14d
    mov     edx, r12d
    call    _st_slot_info               ; rax=local_bytes, ecx=qtype, r8d=kind, r9d=local_sb
    test    rax, rax
    jz      .up_as_snxt
    mov     [rsp + 0], rax              ; local_bytes
    mov     [rsp + 8], ecx              ; qtype
    mov     [rsp + 12], r8d             ; kind
    mov     [rsp + 16], r9d             ; local_sb
    imul    rax, r12
    add     [rel st_total_up_bytes], rax

    xor     ebx, ebx                    ; rank = 0..n_ranks-1
.up_as_rk:
    cmp     ebx, r12d
    jae     .up_as_rec_order

    ; Exact GDN ALPHA+BETA contiguity guard (48*5120*2 = 491,520 B)
    cmp     r13d, 64
    jae     .up_as_no_ab
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .up_as_no_ab
    cmp     r14d, SL_GDN_ALPHA
    jne     .up_as_no_ab
    mov     edi, ebx
    mov     rsi, 491520
    cmp     r12d, 1
    jne     .up_as_ab_ok
    mov     rsi, 983040
.up_as_ab_ok:
    call    _st_slab_ensure_room
.up_as_no_ab:
    ; --embed-host: allocate GL_EMBD ONCE on NUMA Node 0 pinned host memory & share with rank 1
    cmp     dword [rel g_embed_host], 0
    je      .up_as_vram
    cmp     r13d, 64
    jne     .up_as_vram
    cmp     r14d, GL_EMBD
    jne     .up_as_vram
    test    ebx, ebx
    jz      .up_as_eh_r0
    lea     rsi, [rel st_gpu_embd]
    lea     rdi, [rsi + GSLOT_SIZE]
    mov     rax, [rsi + 0]
    mov     [rdi + 0], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    jmp     .up_as_rknxt
.up_as_eh_r0:
    xor     edi, edi
    call    gpu_set_active
    mov     qword [rsp + 32], 1         ; Node 0
    mov     eax, 238                    ; SYS_set_mempolicy
    mov     edi, 2                      ; MPOL_BIND
    lea     rsi, [rsp + 32]
    mov     edx, 64
    syscall
    mov     rdi, [rsp + 0]              ; local_bytes
    mov     rsi, (ST_GPU_ALLOC_SYSMEM | ST_GPU_ALLOC_CPU | ST_GPU_ALLOC_CACHED)
    call    gpu_alloc
    mov     rbp, rax
    mov     eax, 238
    xor     edi, edi                    ; MPOL_DEFAULT
    xor     esi, esi
    xor     edx, edx
    syscall
    mov     [rel st_embd_host_va], rbp
    mov     rax, rbp
    jmp     .up_as_set_gs
.up_as_vram:
    mov     edi, ebx
    mov     rsi, [rsp + 0]
    call    _st_slab_alloc
.up_as_set_gs:
    test    rax, rax
    jz      .up_err
    mov     rbp, rax                    ; gpu_va
    mov     edi, ebx
    mov     esi, r13d
    mov     edx, r14d
    call    _st_gslot_ptr
    mov     [rax + GSLOT_VA], rbp
    mov     ecx, [rsp + 8]
    mov     [rax + GSLOT_QTYPE], ecx
    mov     ecx, [rsp + 16]
    mov     [rax + GSLOT_SB], ecx
.up_as_rknxt:
    inc     ebx
    jmp     .up_as_rk

.up_as_rec_order:
    ; Append (shard_idx, lay, slot, file_off, pref_bytes) to st_order_tab
    mov     eax, r13d
    shl     eax, 4
    add     eax, r14d
    imul    eax, eax, 5
    lea     rcx, [rel st_slot_map]
    lea     rcx, [rcx + rax*4]
    mov     edx, [rsp + 12]             ; kind
    cmp     edx, 1
    je      .up_ro_vfp6
    cmp     edx, 2
    je      .up_ro_i8
    mov     eax, [rcx + ST_ROLE_FULL * 4]
    shl     rax, 8
    lea     rsi, [rel st_tensors]
    add     rsi, rax
    mov     r9, [rsi + TREC_NBYTES]
    jmp     .up_ro_got
.up_ro_vfp6:
    mov     eax, [rcx + ST_ROLE_VFP6_LO4 * 4]
    shl     rax, 8
    lea     rsi, [rel st_tensors]
    add     rsi, rax
    mov     r9, [rsi + TREC_NBYTES]
    mov     eax, [rcx + ST_ROLE_VFP6_HI2 * 4]
    shl     rax, 8
    lea     rdi, [rel st_tensors]
    add     r9, [rdi + rax + TREC_NBYTES]
    mov     eax, [rcx + ST_ROLE_SCALES * 4]
    shl     rax, 8
    add     r9, [rdi + rax + TREC_NBYTES]
    jmp     .up_ro_got
.up_ro_i8:
    mov     eax, [rcx + ST_ROLE_I8_Q8 * 4]
    shl     rax, 8
    lea     rsi, [rel st_tensors]
    add     rsi, rax
    mov     r9, [rsi + TREC_NBYTES]
    mov     eax, [rcx + ST_ROLE_SCALES * 4]
    shl     rax, 8
    lea     rdi, [rel st_tensors]
    add     r9, [rdi + rax + TREC_NBYTES]
.up_ro_got:
    mov     r8d, [rsi + TREC_SHARD_IDX]
    mov     r10, [rsi + TREC_DATA]
    cmp     r8d, [rel st_shard_cnt]
    jae     .up_ro_off_ok
    lea     rdi, [rel st_shard_base]
    mov     rdx, [rdi + r8*8]
    cmp     r10, rdx
    jb      .up_ro_off_ok
    sub     r10, rdx                    ; file offset within shard
.up_ro_off_ok:
    mov     eax, [rel st_order_cnt]
    cmp     eax, ST_MAX_ORDER_SLOTS
    jae     .up_err
    mov     edx, eax
    inc     edx
    mov     [rel st_order_cnt], edx
    shl     rax, 5                      ; * ST_ORDER_STRIDE (32)
    lea     rdi, [rel st_order_tab]
    add     rdi, rax
    mov     [rdi + 0], r8d              ; shard_idx
    mov     [rdi + 4], r13w             ; lay
    mov     [rdi + 6], r14w             ; slot
    mov     [rdi + 8], r10              ; file_off
    mov     [rdi + 16], r9              ; pref_bytes
    mov     qword [rdi + 24], 0
.up_as_snxt:
    inc     r14d
    jmp     .up_as_sl
.up_as_lnxt:
    inc     r13d
    jmp     .up_as_lay

    ; Single-card TP=1 Pass 1b: assign all logical half-0 GSLOTs sequentially from GPU 0 slabs
    ; (preserving half-0 GDN ALPHA+BETA contiguity), then assign logical half-1 GSLOTs sharing
    ; SH_FULL entries (0 B duplication) and bump-allocating sharded halves from GPU 0 slabs.
.up_as_tp1_start:
    xor     r13d, r13d
.up_t1_r0_lay:
    cmp     r13d, 65
    jae     .up_t1_r1_init
    xor     r14d, r14d
    mov     r15d, 16
    cmp     r13d, 64
    jne     .up_t1_r0_sl
    mov     r15d, 4
.up_t1_r0_sl:
    cmp     r14d, r15d
    jae     .up_t1_r0_lnxt
    mov     edi, r13d
    mov     esi, r14d
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .up_t1_r0_snxt
    mov     [rsp + 0], rax
    mov     [rsp + 8], ecx
    mov     [rsp + 12], r8d
    mov     [rsp + 16], r9d
    add     [rel st_total_up_bytes], rax
    cmp     r13d, 64
    jae     .up_t1_r0_noab
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .up_t1_r0_noab
    cmp     r14d, SL_GDN_ALPHA
    jne     .up_t1_r0_noab
    xor     edi, edi
    mov     rsi, 491520
    call    _st_slab_ensure_room
.up_t1_r0_noab:
    cmp     dword [rel g_embed_host], 0
    je      .up_t1_r0_vram
    cmp     r13d, 64
    jne     .up_t1_r0_vram
    cmp     r14d, GL_EMBD
    jne     .up_t1_r0_vram
    xor     edi, edi
    call    gpu_set_active
    mov     qword [rsp + 32], 1
    mov     eax, 238
    mov     edi, 2
    lea     rsi, [rsp + 32]
    mov     edx, 64
    syscall
    mov     rdi, [rsp + 0]
    mov     rsi, (ST_GPU_ALLOC_SYSMEM | ST_GPU_ALLOC_CPU | ST_GPU_ALLOC_CACHED)
    call    gpu_alloc
    mov     rbp, rax
    mov     eax, 238
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    syscall
    mov     [rel st_embd_host_va], rbp
    mov     rax, rbp
    jmp     .up_t1_r0_set
.up_t1_r0_vram:
    xor     edi, edi
    mov     rsi, [rsp + 0]
    call    _st_slab_alloc
.up_t1_r0_set:
    test    rax, rax
    jz      .up_err
    mov     rbp, rax
    xor     edi, edi
    mov     esi, r13d
    mov     edx, r14d
    call    _st_gslot_ptr
    mov     [rax + GSLOT_VA], rbp
    mov     ecx, [rsp + 8]
    mov     [rax + GSLOT_QTYPE], ecx
    mov     ecx, [rsp + 16]
    mov     [rax + GSLOT_SB], ecx
    mov     eax, r13d
    shl     eax, 4
    add     eax, r14d
    imul    eax, eax, 5
    lea     rcx, [rel st_slot_map]
    lea     rcx, [rcx + rax*4]
    mov     edx, [rsp + 12]
    cmp     edx, 1
    je      .up_t1_ro_vfp6
    cmp     edx, 2
    je      .up_t1_ro_i8
    mov     eax, [rcx + ST_ROLE_FULL * 4]
    shl     rax, 8
    lea     rsi, [rel st_tensors]
    add     rsi, rax
    mov     r9, [rsi + TREC_NBYTES]
    jmp     .up_t1_ro_got
.up_t1_ro_vfp6:
    mov     eax, [rcx + ST_ROLE_VFP6_LO4 * 4]
    shl     rax, 8
    lea     rsi, [rel st_tensors]
    add     rsi, rax
    mov     r9, [rsi + TREC_NBYTES]
    mov     eax, [rcx + ST_ROLE_VFP6_HI2 * 4]
    shl     rax, 8
    lea     rdi, [rel st_tensors]
    add     r9, [rdi + rax + TREC_NBYTES]
    mov     eax, [rcx + ST_ROLE_SCALES * 4]
    shl     rax, 8
    add     r9, [rdi + rax + TREC_NBYTES]
    jmp     .up_t1_ro_got
.up_t1_ro_i8:
    mov     eax, [rcx + ST_ROLE_I8_Q8 * 4]
    shl     rax, 8
    lea     rsi, [rel st_tensors]
    add     rsi, rax
    mov     r9, [rsi + TREC_NBYTES]
    mov     eax, [rcx + ST_ROLE_SCALES * 4]
    shl     rax, 8
    lea     rdi, [rel st_tensors]
    add     r9, [rdi + rax + TREC_NBYTES]
.up_t1_ro_got:
    mov     r8d, [rsi + TREC_SHARD_IDX]
    mov     r10, [rsi + TREC_DATA]
    cmp     r8d, [rel st_shard_cnt]
    jae     .up_t1_ro_offok
    lea     rdi, [rel st_shard_base]
    mov     rdx, [rdi + r8*8]
    cmp     r10, rdx
    jb      .up_t1_ro_offok
    sub     r10, rdx
.up_t1_ro_offok:
    mov     eax, [rel st_order_cnt]
    cmp     eax, ST_MAX_ORDER_SLOTS
    jae     .up_err
    lea     edx, [eax + 1]
    mov     [rel st_order_cnt], edx
    shl     rax, 5
    lea     rdi, [rel st_order_tab]
    add     rdi, rax
    mov     [rdi + 0], r8d
    mov     [rdi + 4], r13w
    mov     [rdi + 6], r14w
    mov     [rdi + 8], r10
    mov     [rdi + 16], r9
    mov     qword [rdi + 24], 0
.up_t1_r0_snxt:
    inc     r14d
    jmp     .up_t1_r0_sl
.up_t1_r0_lnxt:
    inc     r13d
    jmp     .up_t1_r0_lay

.up_t1_r1_init:
    xor     r13d, r13d
.up_t1_r1_lay:
    cmp     r13d, 65
    jae     .up_sort_order
    xor     r14d, r14d
    mov     r15d, 16
    cmp     r13d, 64
    jne     .up_t1_r1_sl
    mov     r15d, 4
.up_t1_r1_sl:
    cmp     r14d, r15d
    jae     .up_t1_r1_lnxt
    mov     edi, r13d
    mov     esi, r14d
    mov     edx, 2
    call    _st_slot_info
    test    rax, rax
    jz      .up_t1_r1_snxt
    mov     [rsp + 0], rax
    mov     [rsp + 8], ecx
    mov     [rsp + 16], r9d
    mov     edi, r13d
    mov     esi, r14d
    call    _st_is_shared_full
    test    eax, eax
    jz      .up_t1_r1_shard
    ; Alias logical half 1 directly to logical half 0's GSLOT (0 B duplicated!)
    xor     edi, edi
    mov     esi, r13d
    mov     edx, r14d
    call    _st_gslot_ptr
    mov     rbx, rax
    mov     edi, 1
    mov     esi, r13d
    mov     edx, r14d
    call    _st_gslot_ptr
    mov     rcx, [rbx + 0]
    mov     [rax + 0], rcx
    mov     rcx, [rbx + 8]
    mov     [rax + 8], rcx
    jmp     .up_t1_r1_snxt
.up_t1_r1_shard:
    mov     rax, [rsp + 0]
    add     [rel st_total_up_bytes], rax
    cmp     r13d, 64
    jae     .up_t1_r1_noab
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    je      .up_t1_r1_noab
    cmp     r14d, SL_GDN_ALPHA
    jne     .up_t1_r1_noab
    xor     edi, edi
    mov     rsi, 491520
    call    _st_slab_ensure_room
.up_t1_r1_noab:
    xor     edi, edi
    mov     rsi, [rsp + 0]
    call    _st_slab_alloc
    test    rax, rax
    jz      .up_err
    mov     rbp, rax
    mov     edi, 1
    mov     esi, r13d
    mov     edx, r14d
    call    _st_gslot_ptr
    mov     [rax + GSLOT_VA], rbp
    mov     ecx, [rsp + 8]
    mov     [rax + GSLOT_QTYPE], ecx
    mov     ecx, [rsp + 16]
    mov     [rax + GSLOT_SB], ecx
.up_t1_r1_snxt:
    inc     r14d
    jmp     .up_t1_r1_sl
.up_t1_r1_lnxt:
    inc     r13d
    jmp     .up_t1_r1_lay

    ; Stable insertion sort of st_order_tab by ascending (shard_idx, file_off)
.up_sort_order:
    mov     r15d, [rel st_order_cnt]
    cmp     r15d, 2
    jb      .up_start_pool
    lea     r10, [rel st_order_tab]
    mov     r13d, 1                     ; i = 1..n_order-1
.up_so_i:
    cmp     r13d, r15d
    jae     .up_start_pool
    mov     r11, r13
    shl     r11, 5
    mov     rax, [r10 + r11 + 0]        ; eax = key.shard_idx, hi32 = lay|slot
    mov     rcx, [r10 + r11 + 8]        ; key.file_off
    mov     rdx, [r10 + r11 + 16]       ; key.pref_bytes
    mov     rsi, [r10 + r11 + 24]
    mov     r14, r13                    ; j = i
.up_so_j:
    test    r14, r14
    jz      .up_so_put
    lea     r9, [r14 - 1]
    shl     r9, 5
    mov     r8d, [r10 + r9 + 0]
    cmp     r8d, eax
    jb      .up_so_put
    ja      .up_so_sh
    cmp     [r10 + r9 + 8], rcx
    jbe     .up_so_put
.up_so_sh:
    mov     rdi, [r10 + r9 + 0]
    mov     [r10 + r9 + 32], rdi
    mov     rdi, [r10 + r9 + 8]
    mov     [r10 + r9 + 40], rdi
    mov     rdi, [r10 + r9 + 16]
    mov     [r10 + r9 + 48], rdi
    mov     rdi, [r10 + r9 + 24]
    mov     [r10 + r9 + 56], rdi
    dec     r14
    jmp     .up_so_j
.up_so_put:
    shl     r14, 5
    mov     [r10 + r14 + 0], rax
    mov     [r10 + r14 + 8], rcx
    mov     [r10 + r14 + 16], rdx
    mov     [r10 + r14 + 24], rsi
    inc     r13d
    jmp     .up_so_i

    ; Spawn transient parallel repack worker pool (joined before return; single-thread fallback on EAGAIN)
.up_start_pool:
    call    _st_pool_init

    ; Pass 2: Upload in sequential shard/file-offset order, dispatching both ranks per tensor
    ; while hot in L3/page cache, with SH_FULL single-pack dual-rank broadcast & async DMA!
    mov     r15d, [rel st_order_cnt]
    xor     ebp, ebp                    ; k = 0..n_order-1
    test    r15d, r15d
    jz      .up_ok
    xor     edi, edi
    mov     esi, r15d
    call    _st_prefetch_order_entry
.up_ord_lp:
    cmp     ebp, r15d
    jae     .up_ok
    ; Bounded async POSIX_FADV_WILLNEED lookahead on next tensor (<= 16 MiB)
    lea     edi, [ebp + 1]
    mov     esi, r15d
    call    _st_prefetch_order_entry

    mov     rax, rbp
    shl     rax, 5
    lea     rcx, [rel st_order_tab]
    movzx   r13d, word [rcx + rax + 4]  ; lay
    movzx   r14d, word [rcx + rax + 6]  ; slot

    mov     dword [rel st_bcast_active], 0
    ; --embed-host GL_EMBD: rank 0 only (rank 1 shares rank 0's host VA)
    cmp     dword [rel g_embed_host], 0
    je      .up_chk_bcast
    cmp     r13d, 64
    jne     .up_chk_bcast
    cmp     r14d, GL_EMBD
    jne     .up_chk_bcast
    xor     edi, edi
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, r12d
    call    _st_upload_one_slot
    test    rax, rax
    js      .up_err
    jmp     .up_ord_nxt

.up_chk_bcast:
    ; Replicated SH_FULL under TP=2: pack ONCE into staging slot, DMA to BOTH GPUs!
    cmp     r12d, 2
    jne     .up_ord_ranks
    mov     edi, r13d
    mov     esi, r14d
    call    _st_slot_shard_mode
    cmp     eax, SH_FULL
    jne     .up_ord_ranks
    ; Guard against any rank-dependent TFLAG_NEG_EXP standalone tensor
    mov     eax, r13d
    shl     eax, 4
    add     eax, r14d
    imul    eax, eax, 5
    lea     rcx, [rel st_slot_map]
    mov     eax, [rcx + rax*4 + ST_ROLE_FULL * 4]
    test    eax, eax
    js      .up_do_bcast
    shl     rax, 8
    lea     rcx, [rel st_tensors]
    test    dword [rcx + rax + TREC_FLAGS], TFLAG_NEG_EXP
    jnz     .up_ord_ranks
.up_do_bcast:
    cmp     dword [rel st_tp1_split], 0
    je      .up_do_bcast_tp2
    ; Single-card TP=1: SH_FULL slot[1] aliases slot[0] on GPU 0 -> upload once!
    xor     edi, edi
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, r12d
    call    _st_upload_one_slot
    test    rax, rax
    js      .up_err
    jmp     .up_ord_nxt
.up_do_bcast_tp2:
    xor     edi, edi
    mov     esi, r13d
    mov     edx, r14d
    call    _st_gslot_ptr
    mov     rbx, [rax + GSLOT_VA]       ; va_r0
    mov     edi, 1
    mov     esi, r13d
    mov     edx, r14d
    call    _st_gslot_ptr
    mov     rax, [rax + GSLOT_VA]       ; va_r1
    sub     rax, rbx
    mov     [rel st_bcast_delta], rax
    mov     dword [rel st_bcast_active], 1
    xor     edi, edi
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, r12d
    call    _st_upload_one_slot
    mov     dword [rel st_bcast_active], 0
    test    rax, rax
    js      .up_err
    jmp     .up_ord_nxt

.up_ord_ranks:
    xor     ebx, ebx
.up_or_lp:
    cmp     ebx, r12d
    jae     .up_ord_nxt
    mov     edi, ebx
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, r12d
    call    _st_upload_one_slot
    test    rax, rax
    js      .up_err
    inc     ebx
    jmp     .up_or_lp

.up_ord_nxt:
    inc     ebp
    jmp     .up_ord_lp

.up_ok:
    mov     dword [rel st_bcast_active], 0
    call    _st_pool_destroy
    call    _st_stage_drain_all
    test    rax, rax
    js      .up_err_drained
    cmp     dword [rel st_dma_err], 0
    jne     .up_err_drained
    lea     edi, [r12d - 1]
    cmp     dword [rel st_tp1_split], 0
    je      .up_ok_sa
    xor     edi, edi
.up_ok_sa:
    call    gpu_set_active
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
    mov     dword [rel st_bcast_active], 0
    call    _st_pool_destroy
    call    _st_stage_drain_all
.up_err_drained:
    lea     edi, [r12d - 1]
    cmp     dword [rel st_tp1_split], 0
    je      .up_er_sa
    xor     edi, edi
.up_er_sa:
    call    gpu_set_active
.up_err_early:
    mov     rax, -1
.up_ret:
    mov     dword [rel st_tp1_split], 0
    add     rsp, 40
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
    cmp     dword [rel g_vfp6_i8g64_offset_bin], 0
    jne     .p2d_sgn_ok
    cmp     dword [rdi + TREC_DTYPE], ST_DT_I8
    sete    al
.p2d_sgn_ok:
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
    mov     [rsp + 72], eax             ; M_tiles_loc
    mov     [rsp + 76], edx             ; n_sb_loc

    ; Populate shared read-only job descriptor for parallel zero-imul RD32 tile packer
    mov     rcx, [rsp + 0]
    mov     [rel st_job_src_a], rcx
    mov     rcx, [rsp + 8]
    mov     [rel st_job_src_b], rcx
    mov     rcx, [rsp + 16]
    mov     [rel st_job_src_c], rcx
    mov     rcx, [rsp + 24]
    mov     [rel st_job_stride_a], rcx
    mov     rcx, [rsp + 32]
    mov     [rel st_job_stride_b], rcx
    mov     rcx, [rsp + 40]
    mov     [rel st_job_stride_c], rcx
    mov     [rel st_job_m_tiles_loc], eax
    mov     [rel st_job_n_sb_loc], edx
    mov     ecx, [rsp + 80]
    mov     [rel st_job_row_base], ecx
    mov     ecx, [rsp + 84]
    mov     [rel st_job_tile_bytes], ecx
    mov     ecx, [rsp + 88]
    mov     [rel st_job_is_i8], ecx
    mov     ecx, [rsp + 92]
    mov     [rel st_job_is_i8_sgn], ecx
    mov     ecx, [rsp + 96]
    mov     [rel st_job_shard_mode], ecx
    mov     ecx, [rsp + 100]
    mov     [rel st_job_rank], ecx
    mov     ecx, [rsp + 104]
    mov     [rel st_job_is_hf_vperm], ecx

    ; Precompute integer group divisors ONCE per tensor (zero div inside hot loop!)
    mov     r8d, eax                    ; M_tiles_loc
    mov     r9d, edx                    ; n_sb_loc
    xor     edx, edx
    mov     ecx, 3
    div     ecx
    mov     [rel st_job_m_div3], eax
    mov     eax, r8d
    xor     edx, edx
    mov     ecx, 5
    div     ecx
    mov     [rel st_job_m_div5], eax
    mov     eax, r9d
    xor     edx, edx
    mov     ecx, 3
    div     ecx
    mov     [rel st_job_sb_div3], eax

    mov     eax, r8d
    imul    rax, r9                     ; total_tiles = M_tiles_loc * n_sb_loc
    test    rax, rax
    jz      .p2d_ok
    mov     r12, rax                    ; total_tiles

    cmp     dword [rsp + 108], 0
    je      .p2d_vram_batches

    ; Direct --embed-host sysmem pack: pack entire embedding table across all worker threads!
    mov     qword [rel st_job_base_tile], 0
    mov     rax, [rsp + 48]
    mov     [rel st_job_dst_base], rax
    mov     edi, ST_JOB_P2D
    mov     rsi, r12
    mov     edx, ST_PAR_TILE_MIN
    call    _st_pool_run
    sfence
    jmp     .p2d_ok

.p2d_vram_batches:
    mov     rax, [rel st_stage_slot_sz]
    xor     edx, edx
    mov     ecx, [rsp + 84]             ; tile_bytes (6400 or 8448)
    div     rcx
    test    rax, rax
    jz      .p2d_err
    mov     r13, rax                    ; max_tiles_per_slot
    xor     r14, r14                    ; t_cur = 0
    mov     rbx, [rsp + 48]             ; cur_gpu_va
.p2d_bat_lp:
    cmp     r14, r12
    jae     .p2d_ok
    mov     r15, r12
    sub     r15, r14
    cmp     r15, r13
    cmova   r15, r13                    ; batch_tiles
    mov     [rel st_job_base_tile], r14
    mov     rax, [rel st_stage_va]
    mov     [rel st_job_dst_base], rax
    mov     edi, ST_JOB_P2D
    mov     rsi, r15
    mov     edx, ST_PAR_TILE_MIN
    call    _st_pool_run
    mov     eax, [rsp + 84]
    imul    rax, r15                    ; batch_bytes
    mov     [rsp + 56], rax
    mov     edi, [rsp + 100]            ; rank
    mov     rsi, rbx
    mov     rdx, rax
    call    _st_stage_flush_and_advance
    test    rax, rax
    js      .p2d_err
    add     rbx, [rsp + 56]
    add     r14, r15
    jmp     .p2d_bat_lp

.p2d_ok:
    xor     eax, eax
    jmp     .p2d_ret
.p2d_err:
    mov     rax, -1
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
; Internal: Parallel Zero-imul Sequential-Row RD32 Tile Packer Worker
;   Packs batch-relative tile slice [t_start=rdi .. t_end=rsi) into st_job_dst_base.
;   Reads source rows r = 0..31 strictly sequentially (using involution property of
;   st_wrow_lut: st_wrow_lut[st_wrow_lut[r]] == r) with all 8 sub-blocks + 4 scale
;   groups per row packed in a single cache-line sweep (32 iters vs 384, 3 vs 512 imuls!).
;   100% bit-exact to scalar baseline for VFP6 and INT8 (signed/unsigned) across all modes.
; ============================================================================
_st_p2d_worker:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                    ; 6 pushes (48) + ret (8) + 120 = 176 (16B aligned)
    mov     rax, rsi
    sub     rax, rdi
    jz      .pw_ret
    mov     [rsp + 0], rax              ; rem_tiles
    mov     ecx, [rel st_job_tile_bytes]
    mov     [rsp + 104], ecx
    mov     rax, rdi
    imul    rax, rcx
    add     rax, [rel st_job_dst_base]
    mov     [rsp + 8], rax              ; dst_tile_ptr

    mov     rax, [rel st_job_stride_a]
    mov     [rsp + 72], rax
    mov     rax, [rel st_job_stride_b]
    mov     [rsp + 80], rax
    mov     rax, [rel st_job_stride_c]
    mov     [rsp + 88], rax
    mov     eax, [rel st_job_is_i8]
    mov     [rsp + 96], eax
    mov     eax, [rel st_has_avx2]
    mov     [rsp + 100], eax
    mov     ecx, [rel st_job_n_sb_loc]
    mov     [rsp + 108], ecx

    ; Decompose starting global linear tile index (base_tile + t_start) -> (bm_loc, sb_loc)
    mov     rax, [rel st_job_base_tile]
    add     rax, rdi
    xor     edx, edx
    div     rcx
    mov     [rsp + 16], eax             ; bm_loc
    mov     [rsp + 20], edx             ; sb_loc

    ; Preload INT8 XOR mask once if INT8
    cmp     dword [rsp + 96], 0
    je      .pw_new_bm
    cmp     dword [rsp + 100], 0
    jne     .pw_init_ymm7
    pxor    xmm7, xmm7
    cmp     dword [rel st_job_is_i8_sgn], 0
    je      .pw_new_bm
    movdqa  xmm7, [rel st_xor_i8]
    jmp     .pw_new_bm
.pw_init_ymm7:
    vpxor   ymm7, ymm7, ymm7
    cmp     dword [rel st_job_is_i8_sgn], 0
    je      .pw_new_bm
    vbroadcasti128 ymm7, [rel st_xor_i8]

.pw_new_bm:
    ; Map bm_loc -> tile_row_base and compute row_base_a/b/c ONCE per bm_loc!
    mov     eax, [rsp + 16]             ; bm_loc
    mov     ebx, [rel st_job_shard_mode]
    cmp     ebx, SH_FULL
    je      .pw_bm_mapped
    cmp     ebx, SH_COL_HALF
    je      .pw_bm_mapped
    cmp     ebx, SH_COL_VPERM
    je      .pw_bm_mapped
    cmp     ebx, SH_ROW_HALF
    je      .pw_bm_rh
    cmp     ebx, SH_FRSPEC_EO
    je      .pw_bm_eo
    cmp     ebx, SH_ROW_VPERM
    je      .pw_bm_rvp
    cmp     ebx, SH_QKV_VPERM
    je      .pw_bm_qkvp
.pw_bm_rh:
    cmp     dword [rel st_job_rank], 0
    je      .pw_bm_mapped
    add     eax, [rel st_job_m_tiles_loc]
    jmp     .pw_bm_mapped
.pw_bm_eo:
    shl     eax, 1
    add     eax, [rel st_job_rank]
    jmp     .pw_bm_mapped
.pw_bm_rvp:
    cmp     dword [rel st_job_is_hf_vperm], 0
    je      .pw_bm_rvp_gguf
    mov     ecx, eax
    shr     ecx, 2
    and     eax, 3
    lea     r9, [rel st_hfv_lut]
    movzx   edx, byte [r9 + rcx]
    imul    ecx, dword [rel st_job_rank], 24
    add     edx, ecx
    shl     edx, 2
    add     eax, edx
    jmp     .pw_bm_mapped
.pw_bm_rvp_gguf:
    mov     r9d, [rel st_job_m_div3]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rel st_job_rank]
    imul    eax, r9d
    add     eax, edx
    jmp     .pw_bm_mapped
.pw_bm_qkvp:
    cmp     dword [rel st_job_is_hf_vperm], 0
    je      .pw_bm_qkvp_gguf
    cmp     eax, 32
    jae     .pw_bm_qkv_k
    mov     ecx, [rel st_job_rank]
    shl     ecx, 5
    add     eax, ecx
    jmp     .pw_bm_mapped
.pw_bm_qkv_k:
    cmp     eax, 64
    jae     .pw_bm_qkv_v
    mov     ecx, [rel st_job_rank]
    shl     ecx, 5
    lea     eax, [eax + ecx + 32]
    jmp     .pw_bm_mapped
.pw_bm_qkv_v:
    sub     eax, 64
    mov     ecx, eax
    shr     ecx, 2
    and     eax, 3
    lea     r9, [rel st_hfv_lut]
    movzx   edx, byte [r9 + rcx]
    imul    ecx, dword [rel st_job_rank], 24
    add     edx, ecx
    shl     edx, 2
    lea     eax, [eax + edx + 128]
    jmp     .pw_bm_mapped
.pw_bm_qkvp_gguf:
    mov     r9d, [rel st_job_m_div5]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rel st_job_rank]
    imul    eax, r9d
    add     eax, edx

.pw_bm_mapped:
    shl     eax, 5
    add     eax, [rel st_job_row_base]
    mov     ecx, eax                    ; zero-extended u64 tile_row_base in rcx
    mov     rax, rcx
    imul    rax, [rsp + 72]
    add     rax, [rel st_job_src_a]
    mov     [rsp + 32], rax             ; row_base_a
    mov     rax, rcx
    imul    rax, [rsp + 88]
    add     rax, [rel st_job_src_c]
    mov     [rsp + 48], rax             ; row_base_c
    cmp     dword [rsp + 96], 0
    jne     .pw_tile_lp
    mov     rax, rcx
    imul    rax, [rsp + 80]
    add     rax, [rel st_job_src_b]
    mov     [rsp + 40], rax             ; row_base_b

.pw_tile_lp:
    ; Map sb_loc -> (r12=r13_0, r13=r13_1) for sub 0..3 / 4..7 and (rcx=sg_0, rdx=sg_1) for grp 0..1 / 2..3
    mov     eax, [rsp + 20]             ; sb_loc
    mov     ebx, [rel st_job_shard_mode]
    cmp     ebx, SH_COL_HALF
    je      .pw_sb_ch
    cmp     ebx, SH_COL_VPERM
    je      .pw_sb_cvp
.pw_sb_contig:
    mov     r12d, eax
    shl     r12, 3                      ; r13_0 = sb * 8
    lea     r13, [r12 + 4]              ; r13_1 = sb * 8 + 4
    mov     ecx, eax
    shl     rcx, 2                      ; sg_0 = sb * 4
    lea     rdx, [rcx + 2]              ; sg_1 = sb * 4 + 2
    jmp     .pw_sb_ready
.pw_sb_ch:
    cmp     dword [rel st_job_rank], 0
    je      .pw_sb_contig
    add     eax, [rsp + 108]
    jmp     .pw_sb_contig
.pw_sb_cvp:
    cmp     dword [rel st_job_is_hf_vperm], 0
    je      .pw_sb_cvp_gguf
    shl     eax, 1                      ; sb_loc * 2
    lea     r9, [rel st_hfv_lut]
    imul    r8d, dword [rel st_job_rank], 24
    movzx   r12d, byte [r9 + rax]
    add     r12d, r8d                   ; h0
    movzx   r13d, byte [r9 + rax + 1]
    add     r13d, r8d                   ; h1
    lea     rcx, [r12 * 2]              ; sg_0 = h0 * 2
    lea     rdx, [r13 * 2]              ; sg_1 = h1 * 2
    shl     r12, 2                      ; r13_0 = h0 * 4
    shl     r13, 2                      ; r13_1 = h1 * 4
    jmp     .pw_sb_ready
.pw_sb_cvp_gguf:
    mov     r9d, [rel st_job_sb_div3]
    xor     edx, edx
    div     r9d
    shl     eax, 1
    add     eax, [rel st_job_rank]
    imul    eax, r9d
    add     eax, edx
    jmp     .pw_sb_contig

.pw_sb_ready:
    mov     rbp, [rsp + 8]              ; dst_tile_ptr
    lea     r10, [rel st_wrow_lut]
    cmp     dword [rsp + 96], 0
    jne     .pw_do_i8

    ; --- Pack ONE VFP6 RD32 Tile (6,400 B): 32 sequential source rows, 0 imuls! ---
    mov     rax, [rsp + 48]             ; row_base_c
    lea     rsi, [rax + rcx*2]
    lea     rdi, [rax + rdx*2]
    mov     [rsp + 56], rsi             ; r_sc0
    mov     [rsp + 64], rdi             ; r_sc1
    mov     rax, [rsp + 40]             ; row_base_b
    lea     r14, [rax + r12*8]          ; r_hi0
    lea     r15, [rax + r13*8]          ; r_hi1
    mov     rax, [rsp + 32]             ; row_base_a
    shl     r12, 4
    shl     r13, 4
    add     r12, rax                    ; r_lo0
    add     r13, rax                    ; r_lo1
    mov     r8, [rsp + 72]              ; stride_a
    mov     r9, [rsp + 80]              ; stride_b
    xor     ebx, ebx
.pw_v_row:
    movzx   eax, byte [r10 + rbx]       ; slot = st_wrow_lut[r] (involution!)
    mov     rcx, rax
    shl     rcx, 4
    lea     rdi, [rbp + rcx]            ; dst_lo = tile + slot*16
    movdqu  xmm0, [r12 + 0]
    movdqu  xmm1, [r12 + 16]
    movdqu  xmm2, [r12 + 32]
    movdqu  xmm3, [r12 + 48]
    movdqu  [rdi + 0], xmm0
    movdqu  [rdi + 768], xmm1
    movdqu  [rdi + 1536], xmm2
    movdqu  [rdi + 2304], xmm3
    movdqu  xmm0, [r13 + 0]
    movdqu  xmm1, [r13 + 16]
    movdqu  xmm2, [r13 + 32]
    movdqu  xmm3, [r13 + 48]
    movdqu  [rdi + 3072], xmm0
    movdqu  [rdi + 3840], xmm1
    movdqu  [rdi + 4608], xmm2
    movdqu  [rdi + 5376], xmm3

    lea     rdi, [rbp + rax*8 + 512]    ; dst_hi = tile + 512 + slot*8
    mov     rcx, [r14 + 0]
    mov     rdx, [r14 + 8]
    mov     [rdi + 0], rcx
    mov     [rdi + 768], rdx
    mov     rcx, [r14 + 16]
    mov     rdx, [r14 + 24]
    mov     [rdi + 1536], rcx
    mov     [rdi + 2304], rdx
    mov     rcx, [r15 + 0]
    mov     rdx, [r15 + 8]
    mov     [rdi + 3072], rcx
    mov     [rdi + 3840], rdx
    mov     rcx, [r15 + 16]
    mov     rdx, [r15 + 24]
    mov     [rdi + 4608], rcx
    mov     [rdi + 5376], rdx

    mov     rsi, [rsp + 56]
    mov     rdi, [rsp + 64]
    movzx   ecx, word [rsi + 0]
    movzx   edx, word [rsi + 2]
    mov     [rbp + rax*2 + 6144], cx
    mov     [rbp + rax*2 + 6208], dx
    movzx   ecx, word [rdi + 0]
    movzx   edx, word [rdi + 2]
    mov     [rbp + rax*2 + 6272], cx
    mov     [rbp + rax*2 + 6336], dx
    mov     rcx, [rsp + 88]             ; stride_c
    add     rsi, rcx
    add     rdi, rcx
    mov     [rsp + 56], rsi
    mov     [rsp + 64], rdi

    add     r12, r8
    add     r13, r8
    add     r14, r9
    add     r15, r9
    inc     ebx
    cmp     ebx, 32
    jb      .pw_v_row
    jmp     .pw_tile_nxt

    ; --- Pack ONE INT8 g=64 RD32 Tile (8,448 B): 32 sequential source rows, 0 imuls! ---
.pw_do_i8:
    mov     rax, [rsp + 48]             ; row_base_c
    lea     r14, [rax + rcx*2]          ; r_sc0
    lea     r15, [rax + rdx*2]          ; r_sc1
    mov     rax, [rsp + 32]             ; row_base_a
    shl     r12, 5
    shl     r13, 5
    add     r12, rax                    ; r_q0
    add     r13, rax                    ; r_q1
    mov     r8, [rsp + 72]              ; stride_a
    mov     r9, [rsp + 88]              ; stride_c
    xor     ebx, ebx
    cmp     dword [rsp + 100], 0
    je      .pw_i8_sse2
.pw_i8_avx2:
    movzx   eax, byte [r10 + rbx]
    mov     rcx, rax
    shl     rcx, 5
    lea     rdi, [rbp + rcx]            ; dst_q = tile + slot*32
    vmovdqu ymm0, [r12 + 0]
    vmovdqu ymm1, [r12 + 32]
    vmovdqu ymm2, [r12 + 64]
    vmovdqu ymm3, [r12 + 96]
    vpxor   ymm0, ymm0, ymm7
    vpxor   ymm1, ymm1, ymm7
    vpxor   ymm2, ymm2, ymm7
    vpxor   ymm3, ymm3, ymm7
    vmovdqu [rdi + 0], ymm0
    vmovdqu [rdi + 1024], ymm1
    vmovdqu [rdi + 2048], ymm2
    vmovdqu [rdi + 3072], ymm3
    vmovdqu ymm0, [r13 + 0]
    vmovdqu ymm1, [r13 + 32]
    vmovdqu ymm2, [r13 + 64]
    vmovdqu ymm3, [r13 + 96]
    vpxor   ymm0, ymm0, ymm7
    vpxor   ymm1, ymm1, ymm7
    vpxor   ymm2, ymm2, ymm7
    vpxor   ymm3, ymm3, ymm7
    vmovdqu [rdi + 4096], ymm0
    vmovdqu [rdi + 5120], ymm1
    vmovdqu [rdi + 6144], ymm2
    vmovdqu [rdi + 7168], ymm3
    movzx   ecx, word [r14 + 0]
    movzx   edx, word [r14 + 2]
    mov     [rbp + rax*2 + 8192], cx
    mov     [rbp + rax*2 + 8256], dx
    movzx   ecx, word [r15 + 0]
    movzx   edx, word [r15 + 2]
    mov     [rbp + rax*2 + 8320], cx
    mov     [rbp + rax*2 + 8384], dx
    add     r12, r8
    add     r13, r8
    add     r14, r9
    add     r15, r9
    inc     ebx
    cmp     ebx, 32
    jb      .pw_i8_avx2
    jmp     .pw_tile_nxt

.pw_i8_sse2:
    movzx   eax, byte [r10 + rbx]
    mov     rcx, rax
    shl     rcx, 5
    lea     rdi, [rbp + rcx]
%assign _st_s 0
%rep 4
    movdqu  xmm0, [r12 + _st_s * 32]
    movdqu  xmm1, [r12 + _st_s * 32 + 16]
    pxor    xmm0, xmm7
    pxor    xmm1, xmm7
    movdqu  [rdi + _st_s * 1024], xmm0
    movdqu  [rdi + _st_s * 1024 + 16], xmm1
%assign _st_s _st_s + 1
%endrep
%assign _st_s 0
%rep 4
    movdqu  xmm0, [r13 + _st_s * 32]
    movdqu  xmm1, [r13 + _st_s * 32 + 16]
    pxor    xmm0, xmm7
    pxor    xmm1, xmm7
    movdqu  [rdi + (_st_s + 4) * 1024], xmm0
    movdqu  [rdi + (_st_s + 4) * 1024 + 16], xmm1
%assign _st_s _st_s + 1
%endrep
    movzx   ecx, word [r14 + 0]
    movzx   edx, word [r14 + 2]
    mov     [rbp + rax*2 + 8192], cx
    mov     [rbp + rax*2 + 8256], dx
    movzx   ecx, word [r15 + 0]
    movzx   edx, word [r15 + 2]
    mov     [rbp + rax*2 + 8320], cx
    mov     [rbp + rax*2 + 8384], dx
    add     r12, r8
    add     r13, r8
    add     r14, r9
    add     r15, r9
    inc     ebx
    cmp     ebx, 32
    jb      .pw_i8_sse2

.pw_tile_nxt:
    mov     eax, [rsp + 104]
    add     [rsp + 8], rax
    dec     qword [rsp + 0]
    jz      .pw_exit
    mov     eax, [rsp + 20]
    inc     eax
    cmp     eax, [rsp + 108]
    jb      .pw_same_bm
    mov     dword [rsp + 20], 0
    inc     dword [rsp + 16]
    jmp     .pw_new_bm
.pw_same_bm:
    mov     [rsp + 20], eax
    jmp     .pw_tile_lp

.pw_exit:
    cmp     dword [rsp + 96], 0
    je      .pw_ret
    cmp     dword [rsp + 100], 0
    je      .pw_ret
    vzeroupper
.pw_ret:
    add     rsp, 120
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

; ============================================================================
; st_parse_dlsa_router_file(path [rdi], out_r0 [rsi], out_r1 [rdx], out_hash [rcx])
;   Strictly validates the published 5-tensor dlsa_router.safetensors sidecar:
;     - Regular file, 11,061,002 <= size <= 32 MiB
;     - Bounded JSON header (2 <= hdr_len <= 1 MiB), exact 11,060,992 B payload
;     - Optional "__metadata__" (validates recognized schema keys if present)
;     - Exact 5 tensors (any JSON key order, pairwise non-overlapping offsets):
;         head_bias : F32 [16, 4, 6]          (1,536 B)
;         log_tau   : F32 [16, 4]             (256 B)
;         w_sal     : F32 [16, 4, 192]        (49,152 B)
;         W_k       : F16 [16, 4, 192, 64]    (1,572,864 B)
;         W_q       : F16 [16, 4, 6, 192, 64] (9,437,184 B)
;     - Every F32 and F16 element must be finite (no NaN/Inf)
;   On success: slices TP=2 rank 0 (kv_h 0..1) -> out_r0 (5,530,496 B) and
;   rank 1 (kv_h 2..3) -> out_r1 (5,530,496 B) at canonical zero-transpose
;   offsets {0, 768, 896, 25472, 811904}, writes non-zero canonical 64-bit
;   FNV-1a hash (XOR "DLSARTR1") to *out_hash if non-NULL, returns 0.
;   Evicts page cache via munmap -> fadvise64(DONTNEED) -> close on exit.
;   Returns -2 on ENOENT, -1 on any validation/IO error (atomic: 0 output writes).
; ============================================================================
%define DLSA_PAYLOAD_BYTES      11060992
%define DLSA_RANK_BYTES         5530496
%define DLSA_FILE_MAX_BYTES     33554432

_dlsa_u64:
    call    _json_ws
    cmp     rbx, r15
    jae     .du_err
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .du_err
    xor     eax, eax
.du_lp:
    cmp     rbx, r15
    jae     .du_ok
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .du_ok
    cmp     rax, DLSA_FILE_MAX_BYTES
    ja      .du_err
    imul    rax, rax, 10
    add     rax, rcx
    inc     rbx
    jmp     .du_lp
.du_ok:
    cmp     rax, DLSA_FILE_MAX_BYTES
    ja      .du_err
    xor     edx, edx
    ret
.du_err:
    mov     rdx, -1
    ret

st_parse_dlsa_router_file:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack layout (440 B; 440 + 56 = 496 = 31*16, 16B aligned!):
    ;   [rsp+0]   = out_r0          [rsp+8]   = out_r1
    ;   [rsp+16]  = out_hash        [rsp+24]  = mmap base
    ;   [rsp+32]  = file_sz         [rsp+40]  = data_ptr
    ;   [rsp+48]  = fd (d)          [rsp+52]  = found_mask (d)
    ;   [rsp+56]  = fmask (d)       [rsp+60]  = cur_tid (d)
    ;   [rsp+64]  = meta_seen (d)   [rsp+68]  = pad
    ;   [rsp+72]  = t_start[5] (40B)[rsp+112] = t_end[5] (40B)
    ;   [rsp+152] = key_buf[64]     [rsp+216] = val_buf[64]
    ;   [rsp+280] = stat_buf[144]   (ends at 424 <= 440)
    sub     rsp, 440

    mov     [rsp + 0], rsi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx
    mov     qword [rsp + 24], 0
    mov     qword [rsp + 32], 0
    mov     dword [rsp + 48], -1
    mov     dword [rsp + 52], 0
    mov     dword [rsp + 64], 0

    test    rdi, rdi
    jz      .dr_err
    cmp     byte [rdi], 0
    je      .dr_err
    test    rsi, rsi
    jz      .dr_err
    test    rdx, rdx
    jz      .dr_err

    call    _st_open_ro
    cmp     rax, -2                     ; -ENOENT
    je      .dr_enoent
    test    rax, rax
    js      .dr_err
    mov     [rsp + 48], eax

    mov     edi, eax
    lea     rsi, [rsp + 280]
    mov     eax, ST_SYS_fstat
    syscall
    test    rax, rax
    js      .dr_close_err

    mov     eax, [rsp + 280 + 24]       ; st_mode
    and     eax, 0xF000
    cmp     eax, 0x8000                 ; S_IFREG
    jne     .dr_close_err

    mov     rsi, [rsp + 280 + ST_STAT_ST_SIZE]
    cmp     rsi, (8 + 2 + DLSA_PAYLOAD_BYTES)
    jb      .dr_close_err
    cmp     rsi, DLSA_FILE_MAX_BYTES
    ja      .dr_close_err
    mov     [rsp + 32], rsi

    xor     edi, edi
    mov     edx, ST_PROT_READ
    mov     r10d, ST_MAP_PRIVATE
    mov     r8d, [rsp + 48]
    xor     r9d, r9d
    mov     eax, ST_SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .dr_close_err
    mov     [rsp + 24], rax

    ; Validate 8-byte LE header length and exact 11,060,992 B payload
    mov     rcx, [rax]
    cmp     rcx, 2
    jb      .dr_unmap_err
    cmp     rcx, 0x100000               ; 1 MiB header cap
    ja      .dr_unmap_err
    mov     rdx, [rsp + 32]
    sub     rdx, 8
    cmp     rcx, rdx
    ja      .dr_unmap_err
    sub     rdx, rcx
    cmp     rdx, DLSA_PAYLOAD_BYTES
    jne     .dr_unmap_err

    lea     rbx, [rax + 8]              ; JSON header start
    lea     r15, [rbx + rcx]            ; JSON header end == data_ptr
    mov     [rsp + 40], r15

    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '{'
    jne     .dr_unmap_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '}'
    je      .dr_unmap_err

.dr_top_lp:
    lea     rdi, [rsp + 152]
    mov     esi, 64
    call    _json_str
    test    rax, rax
    js      .dr_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], ':'
    jne     .dr_unmap_err
    inc     rbx

    ; Optional "__metadata__" object (validate any recognized schema keys)
    lea     rdi, [rsp + 152]
    lea     rsi, [rel s_metadata]
    call    _st_streq
    test    eax, eax
    jz      .dr_match_tensor
    cmp     dword [rsp + 64], 0
    jne     .dr_unmap_err               ; reject duplicate __metadata__
    mov     dword [rsp + 64], 1
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '{'
    jne     .dr_unmap_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '}'
    jne     .dr_meta_lp
    inc     rbx
    jmp     .dr_top_sep
.dr_meta_lp:
    lea     rdi, [rsp + 152]
    mov     esi, 64
    call    _json_str
    test    rax, rax
    js      .dr_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], ':'
    jne     .dr_unmap_err
    inc     rbx
    ; Check key against dlsa_meta_checks
    lea     r12, [rel dlsa_meta_checks]
.dr_mchk_lp:
    mov     rsi, [r12]
    test    rsi, rsi
    jz      .dr_meta_skip
    lea     rdi, [rsp + 152]
    call    _st_streq
    test    eax, eax
    jnz     .dr_meta_verify
    add     r12, 16
    jmp     .dr_mchk_lp
.dr_meta_verify:
    lea     rdi, [rsp + 216]
    mov     esi, 64
    call    _json_str
    test    rax, rax
    js      .dr_unmap_err
    lea     rdi, [rsp + 216]
    mov     rsi, [r12 + 8]
    call    _st_streq
    test    eax, eax
    jz      .dr_unmap_err
    jmp     .dr_meta_sep
.dr_meta_skip:
    call    _json_skip_val
    test    rax, rax
    js      .dr_unmap_err
.dr_meta_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .dr_meta_nxt
    cmp     al, '}'
    jne     .dr_unmap_err
    inc     rbx
    jmp     .dr_top_sep
.dr_meta_nxt:
    inc     rbx
    jmp     .dr_meta_lp

.dr_match_tensor:
    xor     ebp, ebp
    lea     r12, [rel dlsa_tdesc]
.dr_mt_lp:
    lea     rdi, [rsp + 152]
    mov     rsi, [r12]
    call    _st_streq
    test    eax, eax
    jnz     .dr_mt_hit
    add     r12, 72
    inc     ebp
    cmp     ebp, 5
    jb      .dr_mt_lp
    jmp     .dr_unmap_err               ; reject unexpected tensor key
.dr_mt_hit:
    mov     eax, 1
    mov     ecx, ebp
    shl     eax, cl
    test    [rsp + 52], eax
    jnz     .dr_unmap_err               ; reject duplicate tensor key
    or      [rsp + 52], eax
    mov     [rsp + 60], ebp
    mov     dword [rsp + 56], 0         ; fmask = 0

    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '{'
    jne     .dr_unmap_err
    inc     rbx
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '}'
    je      .dr_unmap_err

.dr_fld_lp:
    lea     rdi, [rsp + 216]
    mov     esi, 64
    call    _json_str
    test    rax, rax
    js      .dr_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], ':'
    jne     .dr_unmap_err
    inc     rbx

    ; "dtype"
    lea     rdi, [rsp + 216]
    lea     rsi, [rel s_k_dtype]
    call    _st_streq
    test    eax, eax
    jz      .dr_fld_shape
    test    dword [rsp + 56], 1
    jnz     .dr_unmap_err
    lea     rdi, [rsp + 216]
    mov     esi, 64
    call    _json_str
    test    rax, rax
    js      .dr_unmap_err
    lea     rdi, [rsp + 216]
    mov     rsi, [r12 + 8]              ; expected dtype str
    call    _st_streq
    test    eax, eax
    jz      .dr_unmap_err
    or      dword [rsp + 56], 1
    jmp     .dr_fld_sep

.dr_fld_shape:
    lea     rdi, [rsp + 216]
    lea     rsi, [rel s_k_shape]
    call    _st_streq
    test    eax, eax
    jz      .dr_fld_offs
    test    dword [rsp + 56], 2
    jnz     .dr_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '['
    jne     .dr_unmap_err
    inc     rbx
    xor     r13d, r13d                  ; dim index 0..ndim-1
    mov     r14d, [r12 + 16]            ; expected ndim
.dr_sh_lp:
    call    _dlsa_u64
    test    rdx, rdx
    js      .dr_unmap_err
    mov     ecx, [r12 + 24 + r13*4]     ; expected dim
    cmp     rax, rcx
    jne     .dr_unmap_err
    inc     r13d
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     r13d, r14d
    je      .dr_sh_end
    cmp     byte [rbx], ','
    jne     .dr_unmap_err
    inc     rbx
    jmp     .dr_sh_lp
.dr_sh_end:
    cmp     byte [rbx], ']'
    jne     .dr_unmap_err
    inc     rbx
    or      dword [rsp + 56], 2
    jmp     .dr_fld_sep

.dr_fld_offs:
    lea     rdi, [rsp + 216]
    lea     rsi, [rel s_k_offsets]
    call    _st_streq
    test    eax, eax
    jz      .dr_fld_skip
    test    dword [rsp + 56], 4
    jnz     .dr_unmap_err
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], '['
    jne     .dr_unmap_err
    inc     rbx
    call    _dlsa_u64
    test    rdx, rdx
    js      .dr_unmap_err
    mov     r13, rax                    ; start
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], ','
    jne     .dr_unmap_err
    inc     rbx
    call    _dlsa_u64
    test    rdx, rdx
    js      .dr_unmap_err
    mov     r14, rax                    ; end
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    cmp     byte [rbx], ']'
    jne     .dr_unmap_err
    inc     rbx
    ; Validate alignment, ordering, exact byte length, and payload bound
    mov     ecx, [r12 + 20]             ; align_b (2 or 4)
    dec     ecx
    test    r13, rcx
    jnz     .dr_unmap_err
    cmp     r14, r13
    jb      .dr_unmap_err
    cmp     r14, DLSA_PAYLOAD_BYTES
    ja      .dr_unmap_err
    mov     rax, r14
    sub     rax, r13
    cmp     rax, [r12 + 48]             ; expected full_bytes
    jne     .dr_unmap_err
    mov     eax, [rsp + 60]             ; cur_tid
    mov     [rsp + 72 + rax*8], r13
    mov     [rsp + 112 + rax*8], r14
    or      dword [rsp + 56], 4
    jmp     .dr_fld_sep

.dr_fld_skip:
    call    _json_skip_val
    test    rax, rax
    js      .dr_unmap_err

.dr_fld_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .dr_fld_nxt
    cmp     al, '}'
    jne     .dr_unmap_err
    inc     rbx
    cmp     dword [rsp + 56], 7
    jne     .dr_unmap_err
    jmp     .dr_top_sep
.dr_fld_nxt:
    inc     rbx
    jmp     .dr_fld_lp

.dr_top_sep:
    call    _json_ws
    cmp     rbx, r15
    jae     .dr_unmap_err
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .dr_top_nxt
    cmp     al, '}'
    jne     .dr_unmap_err
    inc     rbx
    jmp     .dr_top_done
.dr_top_nxt:
    inc     rbx
    jmp     .dr_top_lp

.dr_top_done:
    call    _json_ws
    cmp     rbx, r15
    jne     .dr_unmap_err               ; trailing non-whitespace bytes
    cmp     dword [rsp + 52], 0x1F      ; all 5 required tensors present
    jne     .dr_unmap_err

    ; Pairwise non-overlapping offset check (sum of exact sizes == DLSA_PAYLOAD_BYTES)
    xor     r12d, r12d
.dr_ov_i:
    lea     r13d, [r12d + 1]
.dr_ov_j:
    cmp     r13d, 5
    jae     .dr_ov_ni
    mov     rax, [rsp + 112 + r12*8]    ; end[i]
    cmp     rax, [rsp + 72 + r13*8]     ; <= start[j]?
    jbe     .dr_ov_ok
    mov     rax, [rsp + 112 + r13*8]    ; end[j]
    cmp     rax, [rsp + 72 + r12*8]     ; <= start[i]?
    ja      .dr_unmap_err
.dr_ov_ok:
    inc     r13d
    jmp     .dr_ov_j
.dr_ov_ni:
    inc     r12d
    cmp     r12d, 4
    jb      .dr_ov_i

    ; Validate finiteness of ALL elements across all 5 tensors (before writing outputs!)
    ; Tensors 0,1,2 are F32; tensors 3,4 are F16.
    xor     ebp, ebp
    lea     r12, [rel dlsa_tdesc]
.dr_fin_t:
    mov     rsi, [rsp + 40]
    add     rsi, [rsp + 72 + rbp*8]
    mov     rcx, [r12 + 48]             ; full_bytes
    cmp     ebp, 3
    jae     .dr_fin_f16
    shr     rcx, 2                      ; num F32
.dr_fin_f32_lp:
    mov     eax, [rsi]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    je      .dr_unmap_err
    add     rsi, 4
    dec     rcx
    jnz     .dr_fin_f32_lp
    jmp     .dr_fin_nxt
.dr_fin_f16:
    shr     rcx, 1                      ; num F16
.dr_fin_f16_lp:
    movzx   eax, word [rsi]
    and     eax, 0x7C00
    cmp     eax, 0x7C00
    je      .dr_unmap_err
    add     rsi, 2
    dec     rcx
    jnz     .dr_fin_f16_lp
.dr_fin_nxt:
    add     r12, 72
    inc     ebp
    cmp     ebp, 5
    jb      .dr_fin_t

    ; Canonical 64-bit FNV-1a payload hash across tensors 0..4 in canonical order
    mov     rax, 0xcbf29ce484222325
    mov     r8,  0x00000100000001b3
    xor     ebp, ebp
    lea     r12, [rel dlsa_tdesc]
.dr_hash_t:
    mov     rsi, [rsp + 40]
    add     rsi, [rsp + 72 + rbp*8]
    mov     rcx, [r12 + 48]
.dr_hash_lp:
    movzx   edx, byte [rsi]
    xor     rax, rdx
    imul    rax, r8
    inc     rsi
    dec     rcx
    jnz     .dr_hash_lp
    add     r12, 72
    inc     ebp
    cmp     ebp, 5
    jb      .dr_hash_t
    mov     rdx, 0x444C534152545231     ; "DLSARTR1"
    xor     rax, rdx
    mov     rdx, 1
    test    rax, rax
    cmovz   rax, rdx
    mov     rcx, [rsp + 16]
    test    rcx, rcx
    jz      .dr_slice
    mov     [rcx], rax

.dr_slice:
    ; Slice [16, 4, ...] -> out_r0[16, 2, ...] (kv_h 0..1) + out_r1[16, 2, ...] (kv_h 2..3)
    ; Tensors 0..3: zero-transpose rep movsq.
    ; Tensor 4 (W_q): transpose each [192, 64] F16 head matrix -> [64, 192] F16 so every
    ; output row is 128B-aligned (384 B = 3 x 8 x LDG.E.128) with 0 B extra VRAM.
    cld
    xor     ebp, ebp
    lea     r12, [rel dlsa_tdesc]
.dr_sl_t:
    mov     rsi, [rsp + 40]
    add     rsi, [rsp + 72 + rbp*8]     ; src start for tensor ebp
    mov     r13, [rsp + 0]
    add     r13, [r12 + 56]             ; out_r0 + dst_off
    mov     r14, [rsp + 8]
    add     r14, [r12 + 56]             ; out_r1 + dst_off
    cmp     ebp, 4
    je      .dr_sl_wq_t
    mov     r8,  [r12 + 64]             ; half_layer_bytes (always multiple of 8)
    shr     r8,  3                      ; qwords per half layer
    mov     r9d, 16                     ; 16 full-attention layers
.dr_sl_l:
    mov     rdi, r13
    mov     rcx, r8
    rep     movsq
    mov     r13, rdi
    mov     rdi, r14
    mov     rcx, r8
    rep     movsq
    mov     r14, rdi
    dec     r9d
    jnz     .dr_sl_l
    jmp     .dr_sl_nxt

.dr_sl_wq_t:
    ; 16 layers x {rank0: 12 heads [192,64]->[64,192], rank1: 12 heads [192,64]->[64,192]}
    ; Each head matrix is 192 * 64 * 2 = 24,576 B; src row stride = 128 B; dst row stride = 384 B.
    mov     r9d, 16
.dr_wq_l:
    xor     r15d, r15d                  ; half_idx = 0 (out_r0), 1 (out_r1)
.dr_wq_h:
    mov     rdi, r13
    test    r15d, r15d
    jz      .dr_wq_gotd
    mov     rdi, r14
.dr_wq_gotd:
    mov     r10d, 12                    ; 2 kv_heads * 6 gqa_groups = 12 matrices per rank/layer
.dr_wq_m:
    xor     ecx, ecx                    ; k = 0..191
.dr_wq_k:
    xor     edx, edx                    ; r = 0..63
    lea     r8, [rdi + rcx*2]           ; &dst[0, k]
.dr_wq_r:
    movzx   eax, word [rsi + rdx*2]     ; src[k, r]
    mov     [r8], ax                    ; dst[r, k]
    add     r8, 384                     ; +192 * 2 B (next dst row)
    inc     edx
    cmp     edx, 64
    jb      .dr_wq_r
    add     rsi, 128                    ; +64 * 2 B (next src row)
    inc     ecx
    cmp     ecx, 192
    jb      .dr_wq_k
    add     rdi, 24576                  ; next dst [64, 192] F16 matrix
    dec     r10d
    jnz     .dr_wq_m
    test    r15d, r15d
    jnz     .dr_wq_sr1
    mov     r13, rdi
    inc     r15d
    jmp     .dr_wq_h
.dr_wq_sr1:
    mov     r14, rdi
    dec     r9d
    jnz     .dr_wq_l

.dr_sl_nxt:
    add     r12, 72
    inc     ebp
    cmp     ebp, 5
    jb      .dr_sl_t

    ; PR #41 eviction order: munmap -> fadvise64(DONTNEED) -> close
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
    mov     eax, ST_SYS_munmap
    syscall
    mov     edi, [rsp + 48]
    xor     esi, esi
    xor     edx, edx
    mov     r10d, ST_POSIX_FADV_DONTNEED
    mov     eax, ST_SYS_fadvise64
    syscall
    mov     edi, [rsp + 48]
    mov     eax, ST_SYS_close
    syscall
    xor     eax, eax
    jmp     .dr_ret

.dr_unmap_err:
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
    mov     eax, ST_SYS_munmap
    syscall
    mov     edi, [rsp + 48]
    xor     esi, esi
    xor     edx, edx
    mov     r10d, ST_POSIX_FADV_DONTNEED
    mov     eax, ST_SYS_fadvise64
    syscall
.dr_close_err:
    mov     edi, [rsp + 48]
    mov     eax, ST_SYS_close
    syscall
.dr_err:
    mov     rax, -1
    jmp     .dr_ret
.dr_enoent:
    mov     rax, -2
.dr_ret:
    add     rsp, 440
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; dlsa_compute_vram_layout(max_seq [edi], key_is_int8 [esi], out_lay [rdx]) -> rax
;   Computes 256B-aligned single-slab per-GPU VRAM sub-offsets for --attn-dlsa.
;   Returns total_bytes per GPU (or 0 if max_seq == 0 or > 262144 or !out_lay).
;   out_lay[0..79] (10 x u64):
;     +0:  max_chunks         +8:  stride_c_max
;     +16: ckey_layer_bytes   +24: csc_layer_bytes
;     +32: off_ckey           +40: off_csc (0 if fp16)
;     +48: off_scores         +56: off_topidx
;     +64: off_nfar           +72: total_bytes
; ============================================================================
dlsa_compute_vram_layout:
    test    edi, edi
    jz      .dvl_zero
    cmp     edi, 262144
    ja      .dvl_zero
    test    rdx, rdx
    jz      .dvl_zero
    mov     eax, edi
    add     eax, 15
    shr     eax, 4                      ; max_chunks
    mov     [rdx + 0], rax
    lea     rcx, [rax + 3]
    and     rcx, ~3                     ; stride_c_max (multiple of 4)
    mov     [rdx + 8], rcx
    ; ckey_layer_bytes = max_chunks * (int8 ? 128 : 256)
    mov     r8, rax
    shl     r8, 8                       ; fp16: 2 kv_h * 64 d_idx * 2 B = 256 B/chunk
    xor     r9d, r9d                    ; csc_layer_bytes = 0 (fp16)
    test    esi, esi
    jz      .dvl_fp16
    shr     r8, 1                       ; int8: 2 kv_h * 64 d_idx * 1 B = 128 B/chunk
    mov     r9, rax
    shl     r9, 3                       ; int8 scales: 2 kv_h * 4 B = 8 B/chunk
.dvl_fp16:
    mov     [rdx + 16], r8
    mov     [rdx + 24], r9
    mov     r10, 0x546400               ; align256(5,530,496) router weights
    mov     [rdx + 32], r10             ; off_ckey
    mov     rax, r8
    shl     rax, 4                      ; * 16 FA layers
    add     rax, 255
    and     rax, ~255
    add     r10, rax
    xor     r11d, r11d
    test    r9, r9
    jz      .dvl_nocsc
    mov     r11, r10                    ; off_csc
    mov     rax, r9
    shl     rax, 4
    add     rax, 255
    and     rax, ~255
    add     r10, rax
.dvl_nocsc:
    mov     [rdx + 40], r11
    mov     [rdx + 48], r10             ; off_scores: [2, 1, stride_c_max] f32
    mov     rax, rcx
    shl     rax, 3                      ; 2 * 4 * stride_c_max
    add     rax, 255
    and     rax, ~255
    add     r10, rax
    mov     [rdx + 56], r10             ; off_topidx: [2, 256] i32 = 2048 B
    add     r10, 0x800
    mov     [rdx + 64], r10             ; off_nfar: [2] u32 (padded 256 B)
    add     r10, 0x100
    mov     [rdx + 72], r10             ; total_bytes
    mov     rax, r10
    ret
.dvl_zero:
    xor     eax, eax
    ret

; ============================================================================
; dlsa_plan_step(start_pos [edi], B [esi], min_seq [edx],
;                p_valid_chunks [rcx], p_last_end_pos [r8], out_plan [r9]) -> eax
;   Pure deterministic D-LSA sparse/dense dispatch & chunk-key watermark planner.
;   Enforces hard dense fallback whenever n_far <= 256 (incl. all kv_len <= 5120)
;   or start_pos < max(min_seq, 5120).
;   Handles speculative reject rollback (clamps *p_valid_chunks to start_pos>>4,
;   preserving all far chunks >= 1024 toks behind!) and unexpected forward jumps
;   (resets *p_valid_chunks to 0 so warm URC restores rebuild cleanly).
;   Does NOT advance *p_valid_chunks or *p_last_end_pos (caller commits post-GPU).
;   out_plan[0..23] (6 x u32):
;     +0: sparse_active (0/1)  +4: n_far          +8:  score_grid_y
;     +12: sync_c_start        +16: sync_n_chunks +20: inv_flags (b0=rewind, b1=jump)
;   Returns eax = sparse_active (0=dense exact bypass, 1=sparse).
; ============================================================================
dlsa_plan_step:
    xor     r10d, r10d                  ; inv_flags = 0
    mov     r11d, [rcx]                 ; valid_chunks
    mov     eax, [r8]                   ; last_end_pos
    cmp     edi, eax
    je      .dps_wm_ok
    ja      .dps_jump
    ; Rewind / rollback / overwrite: clamp valid_chunks <= start_pos >> 4
    mov     eax, edi
    shr     eax, 4
    cmp     r11d, eax
    jbe     .dps_wm_ok
    mov     r11d, eax
    mov     [rcx], r11d
    or      r10d, 1
    jmp     .dps_wm_ok
.dps_jump:
    ; External forward jump (e.g. URC prefix restore without intervening reset)
    test    r11d, r11d
    jz      .dps_wm_ok
    xor     r11d, r11d
    mov     [rcx], r11d
    or      r10d, 2
.dps_wm_ok:
    ; n_far = (start_pos >= 1024) ? ((start_pos - 1024) >> 4) : 0
    xor     eax, eax
    cmp     edi, 1024
    jb      .dps_nf_ok
    lea     eax, [edi - 1024]
    shr     eax, 4
.dps_nf_ok:
    mov     [r9 + 4], eax               ; n_far
    mov     [r9 + 20], r10d             ; inv_flags
    mov     dword [r9 + 0], 0
    mov     dword [r9 + 8], 0
    mov     dword [r9 + 12], 0
    mov     dword [r9 + 16], 0

    ; eff_min = max(min_seq, 5120)
    cmp     edx, 5120
    jae     .dps_min_ok
    mov     edx, 5120
.dps_min_ok:
    cmp     edi, edx
    jb      .dps_dense
    cmp     eax, 256                    ; n_far <= 256 -> all far blocks fit in dense!
    jbe     .dps_dense

    ; Sparse active!
    mov     dword [r9 + 0], 1
    lea     edx, [eax + 3]
    and     edx, ~3                     ; ceil4(n_far)
    add     edx, 127
    shr     edx, 7                      ; score_grid_y = ceil(ceil4(n_far) / 128)
    mov     [r9 + 8], edx
    cmp     r11d, eax
    jae     .dps_no_sync
    mov     [r9 + 12], r11d             ; sync_c_start = valid_chunks
    sub     eax, r11d
    mov     [r9 + 16], eax              ; sync_n_chunks = n_far - valid_chunks
.dps_no_sync:
    mov     eax, 1
    ret
.dps_dense:
    xor     eax, eax
    ret
