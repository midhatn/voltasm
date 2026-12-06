; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; vision_runtime.inc - Pure x86-64 NASM Zero-Libc 4-Pillar Vision Runtime
;   for Qwen3.8-27B (Qwen3_5VisionModel + Interleaved 3D mRoPE [11,11,10]).
;
;   Zero libc. Zero libm. Raw Linux x86-64 syscalls only.
;   Calling Convention: Linux x86-64 System V AMD64 ABI.
;
; Subsystems:
;   1. IEEE-754 BF16/FP32 -> Clamped FP16 RNE Conversion & Temporal Folding
;      (bit-exact W_img = W_{t=0} + W_{t=1} for static images, both HF
;       interleaved [1152,3,2,16,16] and GGUF split weight + weight.1).
;   2. Dual-Source Weight Loader:
;      (a) Native HF visual.* / model.visual.* .safetensors (single file OR
;          sharded model.safetensors.index.json), BF16->FP16 clamped, norms
;          & biases & pos_embed kept FP32, GELU(0)=0 zero-padded
;          (qkv 3456->3584, mlp_fc1/2 4304->4352), 27 contiguous blocks.
;      (b) Unsloth mmproj-BF16.gguf / mmproj-F16.gguf (GGUF v2/v3 header,
;          KV metadata parser, tensor table, split temporal fold).
;      Strict unknown-visual-tensor check (never silently skips .bias).
;   3. 0.00 MiB Permanent VRAM Ephemeral COPY4 Layer-Streaming Engine:
;      - Socket-0 NUMA-pinned host arena (SYS_mmap MAP_HUGETLB -> 4 KiB
;        fallback + SYS_mbind(MPOL_BIND, Node 0) graceful fallback).
;      - Deterministic 30-descriptor async double-buffered COPY4 (NVC3B5)
;        plan into a 64 MiB ping-pong slice of G_ACT_VA (idle before Layer 0).
;      - Single-image GPU 0 solo + NVLink broadcast; multi-image Data-Parallel
;        GPU 0 + GPU 1; optional --vision-resident (448 MiB/GPU), default 0.
;   4. Smart-Resize (factor=32, upscale-capped), Repeat-Last cu_seqlens
;      Builder, and 3D mRoPE (T,H,W) + rope_delta Planner (fresh & cached-
;      prefix multi-turn, bit-exact with Qwen3_5 get_rope_index).
;   5. Pure-NASM Binary P6 PPM / RGB24 Loader (bomb/overflow hardened) +
;      FIPS 180-4 SHA-256 + 4 GiB DDR4 Content-Hashed Embedding Ring Cache.
; ============================================================================
%ifndef VISION_RUNTIME_INC
%define VISION_RUNTIME_INC

; --- Return / Error Codes ---
%define VIS_OK                          0
%define VIS_ERR_INVALID                 -1
%define VIS_ERR_IO                      -2
%define VIS_ERR_FORMAT                  -3
%define VIS_ERR_BOUNDS                  -4
%define VIS_ERR_OOM                     -5
%define VIS_ERR_MISMATCH                -6
%define VIS_ERR_UNKNOWN_TENSOR          -7
%define VIS_ERR_PATCH_LIMIT             -8

; --- Linux x86-64 Syscall Numbers (guarded for co-include safety) ---
%ifndef SYS_read
%define SYS_read                        0
%endif
%ifndef SYS_close
%define SYS_close                       3
%endif
%ifndef SYS_fstat
%define SYS_fstat                       5
%endif
%ifndef SYS_mmap
%define SYS_mmap                        9
%endif
%ifndef SYS_munmap
%define SYS_munmap                      11
%endif
%ifndef SYS_mbind
%define SYS_mbind                       237
%endif
%ifndef SYS_openat
%define SYS_openat                      257
%endif

%define VIS_AT_FDCWD                    -100
%define VIS_O_RDONLY                    0
%define VIS_PROT_READ                   1
%define VIS_PROT_WRITE                  2
%define VIS_PROT_RW                     3
%define VIS_MAP_PRIVATE                 2
%define VIS_MAP_ANONYMOUS               0x20
%define VIS_MAP_HUGETLB                 0x40000
%define VIS_MPOL_BIND                   2
%define VIS_STAT_ST_SIZE_OFF            48

; --- Qwen3.8-27B Vision Model Geometry ---
%define VIS_D_V                         1152
%define VIS_F_V_REAL                    4304
%define VIS_F_V_PAD                     4352
%define VIS_QKV_REAL                    3456
%define VIS_QKV_PAD                     3584
%define VIS_NUM_HEADS                   16
%define VIS_HEAD_DIM                    72
%define VIS_HEAD_DIM_PAD                80
%define VIS_PATCH_SIZE                  16
%define VIS_TEMPORAL_PATCH              2
%define VIS_MERGE_SIZE                  2
%define VIS_FACTOR                      32
%define VIS_PATCH_DIM_FOLDED            768
%define VIS_POS_GRID_SIDE               48
%define VIS_NUM_POS_EMBED               2304
%define VIS_NUM_BLOCKS                  27
%define VIS_MERGER_IN                   4608
%define VIS_OUT_DIM                     5120

; --- Qwen3.8-27B Special Token IDs (248K Vocab) ---
%define VIS_TOK_VISION_START            248053
%define VIS_TOK_VISION_END              248054
%define VIS_TOK_IMAGE_PAD               248056
%define VIS_TOK_VIDEO_PAD               248057

; --- Security & Admission Caps ---
%define VIS_MAX_RAW_PIXELS              33554432
%define VIS_DEFAULT_MIN_PIXELS          65536
%define VIS_DEFAULT_MAX_PIXELS          16777216
%define VIS_MAX_VIT_PATCHES             65536
%define VIS_MAX_ASPECT_RATIO            200

; --- Flags ---
%define VIS_FLAG_RESIDENT               1
%define VIS_FLAG_ALLOW_UNKNOWN          2

; --- Ephemeral COPY4 / Resident VRAM Constants ---
%define VIS_ACT_PINGPONG_BYTES          0x04000000      ; 64 MiB slice of G_ACT_VA
%define VIS_SLOT_STRIDE_BYTES           0x02000000      ; 32 MiB per ping-pong slot
%define VIS_RESIDENT_VRAM_PER_GPU       469762048       ; 448 MiB/GPU (--vision-resident)
%define VIS_DEFAULT_CACHE_BYTES         0x100000000     ; 4 GiB default DDR4 ring
%define VIS_DEFAULT_CACHE_ENTRIES       4096

; --- Contiguous Host Weight Arena Layout (Pre-Padded FP16 + FP32 Norms/Biases) ---
; Global Slice (offset 0, 4096-aligned):
%define VIS_OFF_PATCH_W                 0               ; FP16 [1152, 768]    = 1,769,472 B
%define VIS_OFF_PATCH_B                 1769472         ; FP32 [1152]         =     4,608 B
%define VIS_OFF_POS_EMBED               1774080         ; FP32 [2304, 1152]   = 10,616,832 B
%define VIS_GLOBAL_SIZE                 12394496        ; 4096-aligned (11.82 MiB)

; Per-Block Contiguous Slice (each <= 29.59 MiB < 32 MiB COPY4 ping-pong slot!):
%define VIS_BLK_NORM1_W                 0               ; FP32 [1152]         =     4,608 B
%define VIS_BLK_NORM1_B                 4608            ; FP32 [1152]         =     4,608 B
%define VIS_BLK_NORM2_W                 9216            ; FP32 [1152]         =     4,608 B
%define VIS_BLK_NORM2_B                 13824           ; FP32 [1152]         =     4,608 B
%define VIS_BLK_QKV_B                   18432           ; FP32 [3584] padded  =    14,336 B
%define VIS_BLK_PROJ_B                  32768           ; FP32 [1152]         =     4,608 B
%define VIS_BLK_FC1_B                   37376           ; FP32 [4352] padded  =    17,408 B
%define VIS_BLK_FC2_B                   54784           ; FP32 [1152]         =     4,608 B
%define VIS_BLK_QKV_W                   59392           ; FP16 [3584, 1152]   = 8,257,536 B
%define VIS_BLK_PROJ_W                  8316928         ; FP16 [1152, 1152]   = 2,654,208 B
%define VIS_BLK_FC1_W                   10971136        ; FP16 [4352, 1152]   = 10,027,008 B
%define VIS_BLK_FC2_W                   20998144        ; FP16 [1152, 4352]   = 10,027,008 B
%define VIS_BLK_STRIDE                  31027200        ; 4096-aligned (29.59 MiB)

; Merger Slice (follows 27 blocks):
%define VIS_MERGER_BASE_OFF             (VIS_GLOBAL_SIZE + VIS_NUM_BLOCKS * VIS_BLK_STRIDE)
%define VIS_MRG_NORM_W                  0               ; FP32 [1152]         =     4,608 B
%define VIS_MRG_NORM_B                  4608            ; FP32 [1152]         =     4,608 B
%define VIS_MRG_FC1_B                   9216            ; FP32 [4608]         =    18,432 B
%define VIS_MRG_FC1_W                   27648           ; FP16 [4608, 4608]   = 42,467,328 B
%define VIS_MRG_FC1_STAGE_BYTES         42496000        ; 4096-aligned (40.53 MiB)
%define VIS_MRG_FC2_B                   42496000        ; FP32 [5120]         =    20,480 B
%define VIS_MRG_FC2_W                   42516480        ; FP16 [5120, 4608]   = 47,185,920 B
%define VIS_MRG_FC2_STAGE_BYTES         47206400        ; 4096-aligned (45.02 MiB)
%define VIS_MERGER_TOTAL_SIZE           (VIS_MRG_FC1_STAGE_BYTES + VIS_MRG_FC2_STAGE_BYTES)
%define VIS_ARENA_TOTAL_BYTES           (VIS_MERGER_BASE_OFF + VIS_MERGER_TOTAL_SIZE)

; --- Tensor Kind Enum (for vis_classify_tensor_name) ---
%define VIS_TK_NON_VISUAL               0
%define VIS_TK_PATCH_W                  1       ; HF interleaved [1152,3,2,16,16] or GGUF t=0
%define VIS_TK_PATCH_W1                 2       ; GGUF split t=1 (v.patch_embd.weight.1)
%define VIS_TK_PATCH_B                  3
%define VIS_TK_POS_EMBED                4
%define VIS_TK_BLK_NORM1_W              5
%define VIS_TK_BLK_NORM1_B              6
%define VIS_TK_BLK_NORM2_W              7
%define VIS_TK_BLK_NORM2_B              8
%define VIS_TK_BLK_QKV_W                9
%define VIS_TK_BLK_QKV_B                10
%define VIS_TK_BLK_PROJ_W               11
%define VIS_TK_BLK_PROJ_B               12
%define VIS_TK_BLK_FC1_W                13
%define VIS_TK_BLK_FC1_B                14
%define VIS_TK_BLK_FC2_W                15
%define VIS_TK_BLK_FC2_B                16
%define VIS_TK_MRG_NORM_W               17
%define VIS_TK_MRG_NORM_B               18
%define VIS_TK_MRG_FC1_W                19
%define VIS_TK_MRG_FC1_B                20
%define VIS_TK_MRG_FC2_W                21
%define VIS_TK_MRG_FC2_B                22

; --- Source Dtype Enum ---
%define VIS_DT_BF16                     0
%define VIS_DT_F16                      1
%define VIS_DT_F32                      2

; --- GGUF Constants ---
%define VIS_GGUF_MAGIC                  0x46554747      ; "GGUF"
%define VIS_GGML_TYPE_F32               0
%define VIS_GGML_TYPE_F16               1
%define VIS_GGML_TYPE_BF16              30

; ============================================================================
; Struct Layouts (C-ABI Exact Offsets)
; ============================================================================

; VisPinnedBuf (32 bytes):
;   +0  u64 ptr
;   +8  u64 mapped_bytes
;   +16 u32 used_hugetlb
;   +20 u32 numa_node0_bound
;   +24 u64 reserved
%define VPB_PTR                         0
%define VPB_MAPPED_BYTES                8
%define VPB_USED_HUGETLB                16
%define VPB_NUMA_BOUND                  20
%define VPB_SIZE                        32

; VisWeights (160 bytes):
;   +0  VisPinnedBuf arena (32 bytes)
;   +32 u32 source_format       (0=none, 1=safetensors, 2=gguf)
;   +36 u32 tensors_loaded
;   +40 u32 num_blocks          (default 27)
;   +44 u32 hidden_size         (default 1152)
;   +48 u32 intermediate_size   (default 4304)
;   +52 u32 out_hidden_size     (default 5120)
;   +56 u32 patch_folded        (1 once temporal fold completed)
;   +60 u32 flags
;   +64 u64 total_src_bytes
;   +72 u64 arena_bytes
;   +80 u32 blocks_seen_mask    (27-bit mask of blocks that loaded >=1 tensor)
;   +84 u32 unknown_count
;   +88 u32 global_mask         (per-kind loaded bitmask for global + merger slots)
;   +92 u16 blk_masks[27]       (per-block 12-bit mask for VIS_TK_BLK_* kinds)
;   +146 u8 pad[14]
%define VW_ARENA                        0
%define VW_PTR                          0
%define VW_MAPPED_BYTES                 8
%define VW_USED_HUGETLB                 16
%define VW_NUMA_BOUND                   20
%define VW_SOURCE_FORMAT                32
%define VW_TENSORS_LOADED               36
%define VW_NUM_BLOCKS                   40
%define VW_HIDDEN_SIZE                  44
%define VW_INTERM_SIZE                  48
%define VW_OUT_HIDDEN_SIZE              52
%define VW_PATCH_FOLDED                 56
%define VW_FLAGS                        60
%define VW_TOTAL_SRC_BYTES              64
%define VW_ARENA_BYTES                  72
%define VW_BLOCKS_MASK                  80
%define VW_UNKNOWN_COUNT                84
%define VW_GLOBAL_MASK                  88
%define VW_BLK_MASKS                    92
%define VW_SIZE                         160

; Per-slot completeness bitmasks (prevent duplicate tensors spoofing total count)
%define VIS_GM_PATCH_W                  (1 << 0)
%define VIS_GM_PATCH_W1                 (1 << 1)
%define VIS_GM_PATCH_B                  (1 << 2)
%define VIS_GM_POS_EMBED                (1 << 3)
%define VIS_GM_MRG_NORM_W               (1 << 4)
%define VIS_GM_MRG_NORM_B               (1 << 5)
%define VIS_GM_MRG_FC1_W                (1 << 6)
%define VIS_GM_MRG_FC1_B                (1 << 7)
%define VIS_GM_MRG_FC2_W                (1 << 8)
%define VIS_GM_MRG_FC2_B                (1 << 9)
%define VIS_GLOBAL_MAND_MASK            0x03FD  ; bits 0,2..9 mandatory (bit 1 split GGUF t=1)
%define VIS_BLK_ALL_MASK                0x0FFF  ; all 12 per-block tensor kinds (bits 0..11)

; VisCopyDesc (32 bytes):
;   +0  u64 host_src_ptr
;   +8  u64 gpu_dst_va
;   +16 u32 n_bytes
;   +20 i32 stage_id            (-1=global, 0..26=vit_blk, 27=mrg_fc1, 28=mrg_fc2)
;   +24 u32 pingpong_slot       (0 or 1)
;   +28 u32 flags               (bit0=async_prefetch, bit1=drain_prev_before_copy)
%define VCD_HOST_SRC                    0
%define VCD_GPU_DST                     8
%define VCD_N_BYTES                     16
%define VCD_STAGE_ID                    20
%define VCD_SLOT                        24
%define VCD_FLAGS                       28
%define VCD_SIZE                        32

; VisStreamPlan (64 + 32*32 = 1088 bytes):
;   +0  u64 perm_vram_bytes     (0 default; 448 MiB/GPU if VIS_FLAG_RESIDENT)
;   +8  u64 scratch_vram_bytes  (64 MiB borrowed G_ACT_VA ping-pong)
;   +16 u32 num_descs           (30 ephemeral, 0 resident)
;   +20 u32 num_gpus_used       (1 single-image, 2 multi-image DP)
;   +24 u32 gpu0_images
;   +28 u32 gpu1_images
;   +32 u32 need_nvlink_bcast   (1)
;   +36 u32 resident_mode       (0 or 1)
;   +40 u32 total_patches
;   +44 u32 reserved0
;   +48 u64 total_dma_bytes
;   +56 u64 reserved1
;   +64 VisCopyDesc descs[32]
%define VSP_PERM_VRAM                   0
%define VSP_SCRATCH_VRAM                8
%define VSP_NUM_DESCS                   16
%define VSP_NUM_GPUS                    20
%define VSP_GPU0_IMGS                   24
%define VSP_GPU1_IMGS                   28
%define VSP_NVLINK_BCAST                32
%define VSP_RESIDENT                    36
%define VSP_TOTAL_PATCHES               40
%define VSP_TOTAL_DMA_BYTES             48
%define VSP_DESCS_OFF                   64
%define VSP_MAX_DESCS                   32
%define VSP_SIZE                        (64 + 32 * 32)

; VisGridTHW (12 bytes):
;   +0  u32 t_m
;   +4  u32 h_m
;   +8  u32 w_m
%define VGT_T                           0
%define VGT_H                           4
%define VGT_W                           8
%define VGT_SIZE                        12

; VisImageView (32 bytes):
;   +0  u64 rgb24_ptr
;   +8  u64 n_bytes
;   +16 u32 width
;   +20 u32 height
;   +24 u32 stride
;   +28 u32 reserved
%define VIV_PTR                         0
%define VIV_N_BYTES                     8
%define VIV_WIDTH                       16
%define VIV_HEIGHT                      20
%define VIV_STRIDE                      24
%define VIV_SIZE                        32

; VisCacheEntry (64 bytes):
;   +0  u8  sha256[32]
;   +32 u32 target_w
;   +36 u32 target_h
;   +40 u64 ring_off
;   +48 u64 byte_len
;   +56 u32 n_merged_tokens
;   +60 u32 valid               (1=live, 0=free/evicted)
%define VCE_HASH                        0
%define VCE_TARGET_W                    32
%define VCE_TARGET_H                    36
%define VCE_RING_OFF                    40
%define VCE_BYTE_LEN                    48
%define VCE_N_MERGED                    56
%define VCE_VALID                       60
%define VCE_SIZE                        64

; VisEmbedCache (96 bytes):
;   +0  u64 ring_ptr
;   +8  u64 ring_cap
;   +16 u64 write_head
;   +24 u64 entries_ptr
;   +32 u64 entries_mapped
;   +40 u32 max_entries
;   +44 u32 next_entry_slot
;   +48 u32 live_entries
;   +52 u32 reserved0
;   +56 u64 live_bytes
;   +64 u64 stat_hits
;   +72 u64 stat_misses
;   +80 u64 stat_evictions
;   +88 u64 reserved1
%define VEC_RING_PTR                    0
%define VEC_RING_CAP                    8
%define VEC_WRITE_HEAD                  16
%define VEC_ENTRIES_PTR                 24
%define VEC_ENTRIES_MAPPED              32
%define VEC_MAX_ENTRIES                 40
%define VEC_NEXT_SLOT                   44
%define VEC_LIVE_ENTRIES                48
%define VEC_LIVE_BYTES                  56
%define VEC_HITS                        64
%define VEC_MISSES                      72
%define VEC_EVICTIONS                   80
%define VEC_SIZE                        96

; ============================================================================
; Read-Only Data: FIPS 180-4 SHA-256 Round Constants & GGUF Type Table
; ============================================================================
section .rodata
align 64
vis_sha256_k:
    dd 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5
    dd 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
    dd 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3
    dd 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
    dd 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc
    dd 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
    dd 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7
    dd 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
    dd 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13
    dd 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
    dd 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3
    dd 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
    dd 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5
    dd 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
    dd 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208
    dd 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2

align 32
vis_sha256_iv:
    dd 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a
    dd 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19

align 8
vis_f64_half:           dq 0x3fe0000000000000           ; 0.5
vis_f64_one:            dq 0x3ff0000000000000           ; 1.0
vis_f64_factor:         dq 0x4040000000000000           ; 32.0
vis_f64_max_upscale:    dq 0x4010000000000000           ; 4.0 (transformers #51350 upscale bound)
vis_f32_fp16_max:       dd 0x477fe000                   ; +65504.0f
vis_f32_fp16_min:       dd 0xc77fe000                   ; -65504.0f

; String literals for tensor classification & JSON / GGUF parsing
vis_s_model_visual:     db "model.visual.", 0
vis_s_visual:           db "visual.", 0
vis_s_patch_w:          db "patch_embed.proj.weight", 0
vis_s_patch_b:          db "patch_embed.proj.bias", 0
vis_s_pos_embed:        db "pos_embed.weight", 0
vis_s_blocks_dot:       db "blocks.", 0
vis_s_merger_dot:       db "merger.", 0
vis_s_norm1_w:          db "norm1.weight", 0
vis_s_norm1_b:          db "norm1.bias", 0
vis_s_norm2_w:          db "norm2.weight", 0
vis_s_norm2_b:          db "norm2.bias", 0
vis_s_attn_qkv_w:       db "attn.qkv.weight", 0
vis_s_attn_qkv_b:       db "attn.qkv.bias", 0
vis_s_attn_proj_w:      db "attn.proj.weight", 0
vis_s_attn_proj_b:      db "attn.proj.bias", 0
vis_s_mlp_fc1_w:        db "mlp.linear_fc1.weight", 0
vis_s_mlp_fc1_b:        db "mlp.linear_fc1.bias", 0
vis_s_mlp_fc2_w:        db "mlp.linear_fc2.weight", 0
vis_s_mlp_fc2_b:        db "mlp.linear_fc2.bias", 0
vis_s_mrg_norm_w:       db "norm.weight", 0
vis_s_mrg_norm_b:       db "norm.bias", 0
vis_s_mrg_fc1_w:        db "linear_fc1.weight", 0
vis_s_mrg_fc1_b:        db "linear_fc1.bias", 0
vis_s_mrg_fc2_w:        db "linear_fc2.weight", 0
vis_s_mrg_fc2_b:        db "linear_fc2.bias", 0

; GGUF mmproj names (v.*, mm.*)
vis_s_v_dot:            db "v.", 0
vis_s_mm_dot:           db "mm.", 0
vis_s_v_patch_w:        db "patch_embd.weight", 0
vis_s_v_patch_w1:       db "patch_embd.weight.1", 0
vis_s_v_patch_b:        db "patch_embd.bias", 0
vis_s_v_pos_embd:       db "position_embd.weight", 0
vis_s_v_post_ln_w:      db "post_ln.weight", 0
vis_s_v_post_ln_b:      db "post_ln.bias", 0
vis_s_v_blk_dot:        db "blk.", 0
vis_s_g_ln1_w:          db "ln1.weight", 0
vis_s_g_ln1_b:          db "ln1.bias", 0
vis_s_g_ln2_w:          db "ln2.weight", 0
vis_s_g_ln2_b:          db "ln2.bias", 0
vis_s_g_qkv_w:          db "attn_qkv.weight", 0
vis_s_g_qkv_b:          db "attn_qkv.bias", 0
vis_s_g_out_w:          db "attn_out.weight", 0
vis_s_g_out_b:          db "attn_out.bias", 0
vis_s_g_up_w:           db "ffn_up.weight", 0
vis_s_g_up_b:           db "ffn_up.bias", 0
vis_s_g_dn_w:           db "ffn_down.weight", 0
vis_s_g_dn_b:           db "ffn_down.bias", 0
vis_s_mm_0_w:           db "0.weight", 0
vis_s_mm_0_b:           db "0.bias", 0
vis_s_mm_2_w:           db "2.weight", 0
vis_s_mm_2_b:           db "2.bias", 0

; JSON & GGUF KV keys
vis_s_j_dtype:          db "dtype", 0
vis_s_j_shape:          db "shape", 0
vis_s_j_offsets:        db "data_offsets", 0
vis_s_j_meta:           db "__metadata__", 0
vis_s_j_weight_map:     db "weight_map", 0
vis_s_j_bf16:           db "BF16", 0
vis_s_j_f16:            db "F16", 0
vis_s_j_f32:            db "F32", 0
vis_s_idx_suffix:       db "/model.safetensors.index.json", 0
vis_s_single_suffix:    db "/model-vision.safetensors", 0
vis_s_g_align:          db "general.alignment", 0
vis_s_g_blk_cnt:        db "clip.vision.block_count", 0
vis_s_g_embd_len:       db "clip.vision.embedding_length", 0
vis_s_g_ff_len:         db "clip.vision.feed_forward_length", 0
vis_s_g_proj_dim:       db "clip.vision.projection_dim", 0
vis_s_g_head_cnt:       db "clip.vision.attention.head_count", 0
vis_s_g_patch_sz:       db "clip.vision.patch_size", 0
vis_s_g_merge_sz:       db "clip.vision.spatial_merge_size", 0
vis_s_g_img_sz:         db "clip.vision.image_size", 0

; Expected tensor shape table indexed by VIS_TK_* (0..22): {ndims, d0_st, d1_st}.
; Safetensors uses row-major [d0_st, d1_st]; GGUF swaps 2D dims to [d1_st, d0_st].
; Kinds 1 (PATCH_W) and 2 (PATCH_W1) are 4D/5D and checked directly in _vis_check_tensor_shape.
align 4
vis_shape_tbl:
    dd 0, 0, 0                                  ; 0  VIS_TK_NON_VISUAL
    dd 0, 0, 0                                  ; 1  VIS_TK_PATCH_W (special)
    dd 0, 0, 0                                  ; 2  VIS_TK_PATCH_W1 (special)
    dd 1, VIS_D_V, 0                            ; 3  VIS_TK_PATCH_B
    dd 2, VIS_NUM_POS_EMBED, VIS_D_V            ; 4  VIS_TK_POS_EMBED
    dd 1, VIS_D_V, 0                            ; 5  VIS_TK_BLK_NORM1_W
    dd 1, VIS_D_V, 0                            ; 6  VIS_TK_BLK_NORM1_B
    dd 1, VIS_D_V, 0                            ; 7  VIS_TK_BLK_NORM2_W
    dd 1, VIS_D_V, 0                            ; 8  VIS_TK_BLK_NORM2_B
    dd 2, VIS_QKV_REAL, VIS_D_V                 ; 9  VIS_TK_BLK_QKV_W
    dd 1, VIS_QKV_REAL, 0                       ; 10 VIS_TK_BLK_QKV_B
    dd 2, VIS_D_V, VIS_D_V                      ; 11 VIS_TK_BLK_PROJ_W
    dd 1, VIS_D_V, 0                            ; 12 VIS_TK_BLK_PROJ_B
    dd 2, VIS_F_V_REAL, VIS_D_V                 ; 13 VIS_TK_BLK_FC1_W
    dd 1, VIS_F_V_REAL, 0                       ; 14 VIS_TK_BLK_FC1_B
    dd 2, VIS_D_V, VIS_F_V_REAL                 ; 15 VIS_TK_BLK_FC2_W
    dd 1, VIS_D_V, 0                            ; 16 VIS_TK_BLK_FC2_B
    dd 1, VIS_D_V, 0                            ; 17 VIS_TK_MRG_NORM_W
    dd 1, VIS_D_V, 0                            ; 18 VIS_TK_MRG_NORM_B
    dd 2, VIS_MERGER_IN, VIS_MERGER_IN          ; 19 VIS_TK_MRG_FC1_W
    dd 1, VIS_MERGER_IN, 0                      ; 20 VIS_TK_MRG_FC1_B
    dd 2, VIS_OUT_DIM, VIS_MERGER_IN            ; 21 VIS_TK_MRG_FC2_W
    dd 1, VIS_OUT_DIM, 0                        ; 22 VIS_TK_MRG_FC2_B

; ============================================================================
; Text Section
; ============================================================================
section .text

global vis_f32_to_f16
global vis_f16_to_f32
global vis_bf16_to_f16
global vis_bf16_buf_to_f16
global vis_fold_temporal_patch_embd
global vis_alloc_pinned_numa0
global vis_free_pinned
global vis_classify_tensor_name
global vis_load_safetensors_file
global vis_load_safetensors_dir
global vis_load_mmproj_gguf
global vis_load_auto
global vis_weights_is_complete
global vis_weights_close
global vis_plan_copy4_stream
global vis_smart_resize
global vis_build_cu_seqlens
global vis_plan_mrope_3d
global vis_parse_ppm_p6
global vis_ingest_rgb24
global vis_sha256
global vis_cache_init
global vis_cache_destroy
global vis_cache_put
global vis_cache_get

; ============================================================================
; Internal Helpers: String Prefix / Exact Match / Copy
; ============================================================================
; _vis_streq_n(rdi=s, rsi=len, rdx=cstr) -> eax=1 if exact match, else 0
_vis_streq_n:
    xor     ecx, ecx
.eq_lp:
    movzx   eax, byte [rdx + rcx]
    test    al, al
    jz      .eq_end
    cmp     rcx, rsi
    jae     .eq_no
    cmp     al, [rdi + rcx]
    jne     .eq_no
    inc     rcx
    jmp     .eq_lp
.eq_end:
    cmp     rcx, rsi
    jne     .eq_no
    mov     eax, 1
    ret
.eq_no:
    xor     eax, eax
    ret

; _vis_starts_with_n(rdi=s, rsi=len, rdx=prefix_cstr) -> eax=prefix_len (>0) or 0
_vis_starts_with_n:
    xor     ecx, ecx
.sw_lp:
    movzx   eax, byte [rdx + rcx]
    test    al, al
    jz      .sw_yes
    cmp     rcx, rsi
    jae     .sw_no
    cmp     al, [rdi + rcx]
    jne     .sw_no
    inc     rcx
    jmp     .sw_lp
.sw_yes:
    mov     eax, ecx
    ret
.sw_no:
    xor     eax, eax
    ret

; _vis_memcpy(rdi=dst, rsi=src, rdx=n)
_vis_memcpy:
    test    rdx, rdx
    jz      .mc_done
    mov     rcx, rdx
    shr     rcx, 3
    jz      .mc_tail
    rep     movsq
.mc_tail:
    mov     rcx, rdx
    and     rcx, 7
    jz      .mc_done
    rep     movsb
.mc_done:
    ret

; _vis_memset_zero(rdi=dst, rsi=n)
_vis_memset_zero:
    test    rsi, rsi
    jz      .mz_done
    xor     eax, eax
    mov     rcx, rsi
    shr     rcx, 3
    jz      .mz_tail
    rep     stosq
.mz_tail:
    mov     rcx, rsi
    and     rcx, 7
    jz      .mz_done
    rep     stosb
.mz_done:
    ret

; ============================================================================
; 1. IEEE-754 Conversions & Bit-Exact Temporal Patch Folding
; ============================================================================

; uint16_t vis_f32_to_f16(float x in xmm0) -> ax (clamped to [-65504, +65504], RNE)
; Internal fast entry _vis_f32bits_to_f16(edi=f32_bits) -> eax=u16
vis_f32_to_f16:
    movd    edi, xmm0
_vis_f32bits_to_f16:
    mov     eax, edi
    mov     ecx, eax
    shr     ecx, 16
    and     ecx, 0x8000                 ; ecx = sign bit at bit 15
    and     eax, 0x7fffffff             ; eax = |x| bits
    cmp     eax, 0x7f800000
    ja      .f16_nan
    cmp     eax, 0x477fe000             ; > 65504.0f -> clamp to 65504.0 (0x7bff)!
    jae     .f16_clamp_max
    cmp     eax, 0x38800000             ; < 2^-14 -> subnormal or zero
    jb      .f16_subnorm
    ; Normal FP16: bias adjust -112 (127 -> 15), RNE rounding at bit 12
    sub     eax, 0x38000000             ; exp -= 112
    mov     edx, eax
    shr     edx, 13
    and     edx, 1                      ; LSB of mantissa for ties-to-even
    add     edx, 0x00000fff             ; +0xfff + lsb
    add     eax, edx
    shr     eax, 13
    cmp     eax, 0x7bff
    jbe     .f16_pack
    mov     eax, 0x7bff
.f16_pack:
    or      eax, ecx
    ret
.f16_clamp_max:
    mov     eax, 0x7bff
    or      eax, ecx
    ret
.f16_nan:
    mov     eax, 0x7e00
    or      eax, ecx
    ret
.f16_subnorm:
    cmp     eax, 0x33000000             ; < 2^-25 -> flush to signed zero
    jb      .f16_zero
    mov     edx, eax
    shr     edx, 23                     ; f32 biased exp (102..112)
    mov     r8d, 113
    sub     r8d, edx                    ; shift = 113 - exp (1..11)
    and     eax, 0x007fffff
    or      eax, 0x00800000             ; restore implicit 1 -> 24-bit significand
    ; We want (eax >> (r8d + 13)) with RNE!
    add     r8d, 13                     ; total right shift (14..24)
    push    rcx
    mov     ecx, r8d
    mov     edx, 1
    shl     edx, cl
    shr     edx, 1                      ; half = 1 << (shift - 1)
    mov     r9d, eax
    shr     r9d, cl
    and     r9d, 1                      ; lsb
    dec     edx                         ; (half - 1)
    add     edx, r9d                    ; round bias = half - 1 + lsb
    add     eax, edx
    shr     eax, cl
    pop     rcx
    or      eax, ecx
    ret
.f16_zero:
    mov     eax, ecx
    ret

; float vis_f16_to_f32(uint16_t h in edi) -> xmm0
; Internal fast entry _vis_f16_to_f32bits(edi=u16) -> eax=f32_bits
vis_f16_to_f32:
    call    _vis_f16_to_f32bits
    movd    xmm0, eax
    ret

_vis_f16_to_f32bits:
    movzx   eax, di
    mov     ecx, eax
    and     ecx, 0x8000
    shl     ecx, 16                     ; sign bit at bit 31
    mov     edx, eax
    shr     edx, 10
    and     edx, 0x1f                   ; 5-bit exp
    and     eax, 0x03ff                 ; 10-bit mant
    test    edx, edx
    jz      .h2f_zero_sub
    cmp     edx, 31
    je      .h2f_inf_nan
    add     edx, 112                    ; exp + (127 - 15)
    shl     edx, 23
    shl     eax, 13
    or      eax, edx
    or      eax, ecx
    ret
.h2f_inf_nan:
    shl     eax, 13
    or      eax, 0x7f800000
    or      eax, ecx
    ret
.h2f_zero_sub:
    test    eax, eax
    jz      .h2f_zero
    ; Normalize subnormal: shift left until bit 10 is set
    mov     edx, 113                    ; exp starts at 127 - 14
.h2f_norm_lp:
    test    eax, 0x0400
    jnz     .h2f_norm_done
    shl     eax, 1
    dec     edx
    jmp     .h2f_norm_lp
.h2f_norm_done:
    and     eax, 0x03ff
    shl     eax, 13
    shl     edx, 23
    or      eax, edx
    or      eax, ecx
    ret
.h2f_zero:
    mov     eax, ecx
    ret

; uint16_t vis_bf16_to_f16(uint16_t b in edi) -> ax
vis_bf16_to_f16:
    movzx   edi, di
    shl     edi, 16
    jmp     _vis_f32bits_to_f16

; void vis_bf16_buf_to_f16(rdi=dst_f16, rsi=src_bf16, rdx=count)
vis_bf16_buf_to_f16:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    test    r13, r13
    jz      .b2h_done
.b2h_lp:
    movzx   edi, word [r12]
    shl     edi, 16
    call    _vis_f32bits_to_f16
    mov     [rbx], ax
    add     r12, 2
    add     rbx, 2
    dec     r13
    jnz     .b2h_lp
.b2h_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: _vis_load_elem_f32(rdi=base, rsi=elem_idx, edx=src_dtype) -> xmm0 (f32)
_vis_load_elem_f32:
    cmp     edx, VIS_DT_BF16
    je      .le_bf16
    cmp     edx, VIS_DT_F16
    je      .le_f16
    movss   xmm0, [rdi + rsi*4]
    ret
.le_bf16:
    movzx   eax, word [rdi + rsi*2]
    shl     eax, 16
    movd    xmm0, eax
    ret
.le_f16:
    movzx   edi, word [rdi + rsi*2]
    call    _vis_f16_to_f32bits
    movd    xmm0, eax
    ret

; int vis_fold_temporal_patch_embd(
;     rdi = uint16_t *dst_f16   ([out_dim, 3, 16, 16] = out_dim * 768 FP16),
;     rsi = const void *src0    (interleaved [out_dim, 3, 2, 16, 16] if src1==NULL; else t=0 [out_dim, 768]),
;     rdx = const void *src1    (NULL for HF interleaved; non-NULL for GGUF split t=1 [out_dim, 768]),
;     ecx = uint32_t src_dtype  (0=BF16, 1=F16, 2=F32),
;     r8d = uint32_t out_dim    (default 1152; 0 -> 1152)
; ) -> eax = VIS_OK or error
vis_fold_temporal_patch_embd:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    test    rdi, rdi
    jz      .ft_einval
    test    rsi, rsi
    jz      .ft_einval
    cmp     ecx, 2
    ja      .ft_einval
    test    r8d, r8d
    jnz     .ft_has_od
    mov     r8d, VIS_D_V
.ft_has_od:
    mov     rbx, rdi                    ; dst_f16
    mov     r12, rsi                    ; src0
    mov     r13, rdx                    ; src1 (NULL or split t=1)
    mov     r14d, ecx                   ; src_dtype
    mov     r15d, r8d                   ; out_dim

    test    r13, r13
    jnz     .ft_split_mode

    ; Mode A: HF Interleaved [out_dim, C=3, T=2, H=16, W=16]
    ; For o in [0, out_dim), c in [0, 3), p in [0, 256):
    ;   idx0 = ((o*3 + c)*2 + 0)*256 + p = (o*3 + c)*512 + p
    ;   idx1 = idx0 + 256
    ;   dst_idx = (o*3 + c)*256 + p
    imul    rax, r15, 3                 ; total (o, c) planes = out_dim * 3
    mov     [rsp], rax                  ; plane_count
    mov     qword [rsp + 8], 0
.ft_hf_plane:
    mov     rax, [rsp + 8]
    cmp     rax, [rsp]
    jae     .ft_ok
    xor     r15d, r15d                  ; p = 0..255
.ft_hf_pix:
    mov     rsi, [rsp + 8]
    shl     rsi, 9                      ; (o*3 + c) * 512
    add     rsi, r15                    ; idx0
    mov     rdi, r12
    mov     edx, r14d
    call    _vis_load_elem_f32
    movss   xmm1, xmm0
    mov     rsi, [rsp + 8]
    shl     rsi, 9
    add     rsi, r15
    add     rsi, 256                    ; idx1 (t=1)
    mov     rdi, r12
    mov     edx, r14d
    call    _vis_load_elem_f32
    addss   xmm0, xmm1                  ; bit-exact FP32 sum W_{t=0} + W_{t=1}
    movd    edi, xmm0
    call    _vis_f32bits_to_f16
    mov     rcx, [rsp + 8]
    shl     rcx, 8                      ; (o*3 + c) * 256
    add     rcx, r15
    mov     [rbx + rcx*2], ax
    inc     r15d
    cmp     r15d, 256
    jb      .ft_hf_pix
    inc     qword [rsp + 8]
    jmp     .ft_hf_plane

.ft_split_mode:
    ; Mode B: GGUF Split src0[out_dim*768] + src1[out_dim*768]
    imul    rax, r15, VIS_PATCH_DIM_FOLDED
    mov     [rsp], rax                  ; total elems
    xor     r15d, r15d
.ft_sp_lp:
    cmp     r15, [rsp]
    jae     .ft_ok
    mov     rdi, r12
    mov     rsi, r15
    mov     edx, r14d
    call    _vis_load_elem_f32
    movss   xmm1, xmm0
    mov     rdi, r13
    mov     rsi, r15
    mov     edx, r14d
    call    _vis_load_elem_f32
    addss   xmm0, xmm1
    movd    edi, xmm0
    call    _vis_f32bits_to_f16
    mov     [rbx + r15*2], ax
    inc     r15
    jmp     .ft_sp_lp

.ft_ok:
    xor     eax, eax
    jmp     .ft_ret
.ft_einval:
    mov     eax, VIS_ERR_INVALID
.ft_ret:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 2. Socket-0 NUMA-Pinned Host Allocator (MAP_HUGETLB -> 4 KiB + SYS_mbind)
; ============================================================================

; int vis_alloc_pinned_numa0(rdi = uint64_t bytes, rsi = VisPinnedBuf *out)
vis_alloc_pinned_numa0:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; [rsp] = nodemask (u64 = 1ULL << 0)
    test    rdi, rdi
    jz      .ap_einval
    test    rsi, rsi
    jz      .ap_einval
    mov     rbx, rsi
    ; Zero output struct
    xor     eax, eax
    mov     [rbx + VPB_PTR], rax
    mov     [rbx + VPB_MAPPED_BYTES], rax
    mov     [rbx + VPB_USED_HUGETLB], eax
    mov     [rbx + VPB_NUMA_BOUND], eax
    ; Align outward to 2 MiB boundary (HugeTLB / NVRM pin alignment, Mooncake #5215)
    mov     r12, rdi
    add     r12, 0x1fffff
    jc      .ap_einval
    and     r12, ~0x1fffff

    ; Attempt 1: 2 MiB MAP_HUGETLB anonymous mmap
    xor     edi, edi
    mov     rsi, r12
    mov     edx, VIS_PROT_RW
    mov     r10d, (VIS_MAP_PRIVATE | VIS_MAP_ANONYMOUS | VIS_MAP_HUGETLB)
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jb      .ap_got_huge

    ; Attempt 2: 4 KiB anonymous mmap fallback
    xor     edi, edi
    mov     rsi, r12
    mov     edx, VIS_PROT_RW
    mov     r10d, (VIS_MAP_PRIVATE | VIS_MAP_ANONYMOUS)
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .ap_oom
    mov     r13, rax
    mov     dword [rbx + VPB_USED_HUGETLB], 0
    jmp     .ap_mbind

.ap_got_huge:
    mov     r13, rax
    mov     dword [rbx + VPB_USED_HUGETLB], 1

.ap_mbind:
    mov     [rbx + VPB_PTR], r13
    mov     [rbx + VPB_MAPPED_BYTES], r12
    ; Bind to NUMA Node 0 (Socket 0 hosting PCIe Gen3 x16 GPUs)
    mov     qword [rsp], 1              ; nodemask = bit 0 (Node 0)
    mov     rdi, r13                    ; addr
    mov     rsi, r12                    ; len
    mov     edx, VIS_MPOL_BIND          ; mode = MPOL_BIND
    lea     r10, [rsp]                  ; nodemask ptr
    mov     r8d, 64                     ; maxnode
    xor     r9d, r9d                    ; flags
    mov     eax, SYS_mbind
    syscall
    test    rax, rax
    jnz     .ap_ok                      ; graceful fallback if non-NUMA / unprivileged
    mov     dword [rbx + VPB_NUMA_BOUND], 1
.ap_ok:
    xor     eax, eax
    jmp     .ap_ret
.ap_einval:
    mov     eax, VIS_ERR_INVALID
    jmp     .ap_ret
.ap_oom:
    mov     eax, VIS_ERR_OOM
.ap_ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; void vis_free_pinned(rdi = VisPinnedBuf *buf)
vis_free_pinned:
    push    rbx
    test    rdi, rdi
    jz      .fp_ret
    mov     rbx, rdi
    mov     rdi, [rbx + VPB_PTR]
    mov     rsi, [rbx + VPB_MAPPED_BYTES]
    test    rdi, rdi
    jz      .fp_zero
    test    rsi, rsi
    jz      .fp_zero
    mov     eax, SYS_munmap
    syscall
.fp_zero:
    xor     eax, eax
    mov     [rbx + VPB_PTR], rax
    mov     [rbx + VPB_MAPPED_BYTES], rax
    mov     [rbx + VPB_USED_HUGETLB], eax
    mov     [rbx + VPB_NUMA_BOUND], eax
.fp_ret:
    pop     rbx
    ret

; ============================================================================
; 3. Tensor Name Classifier (HF visual.* / model.visual.* AND GGUF v.* / mm.*)
; ============================================================================

; int vis_classify_tensor_name(
;     rdi = const char *name,
;     esi = uint32_t name_len,
;     rdx = uint32_t *out_block,
;     rcx = uint32_t *out_kind
; ) -> eax = VIS_OK (kind=0 if non-visual, 1..22 if visual) OR VIS_ERR_UNKNOWN_TENSOR
vis_classify_tensor_name:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    test    rdi, rdi
    jz      .cl_einval
    test    rdx, rdx
    jz      .cl_einval
    test    rcx, rcx
    jz      .cl_einval
    mov     dword [rdx], 0
    mov     dword [rcx], VIS_TK_NON_VISUAL
    mov     r12, rdi                    ; ptr
    mov     r13d, esi                   ; len (zero-extended in r13)
    mov     r14, rdx                    ; out_block
    mov     r15, rcx                    ; out_kind

    ; --- Path A: HF "model.visual." or "visual." ---
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_model_visual]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .cl_hf_rest
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_visual]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .cl_hf_rest

    ; --- Path B: GGUF "v." ---
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_dot]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .cl_gguf_v

    ; --- Path C: GGUF "mm." ---
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mm_dot]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .cl_gguf_mm

    ; Not a vision tensor (e.g. model.language_model.* in shared shard)
    xor     eax, eax
    jmp     .cl_ret

.cl_hf_rest:
    add     r12, rax
    sub     r13, rax

    ; Check blocks.<N>.
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_blocks_dot]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .cl_hf_blk

    ; Check merger.
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_merger_dot]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .cl_hf_mrg

    ; Global HF visual tensors
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_patch_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_patch_w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_patch_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_patch_b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_pos_embed]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_pos_embed
    jmp     .cl_unknown

.cl_hf_blk:
    add     r12, rax
    sub     r13, rax
    call    _vis_parse_blk_num
    test    eax, eax
    js      .cl_unknown
    mov     [r14], eax
    ; Suffix table for HF block tensors
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_norm1_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n1w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_norm1_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n1b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_norm2_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n2w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_norm2_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n2b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_attn_qkv_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_qkvw
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_attn_qkv_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_qkvb
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_attn_proj_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_prjw
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_attn_proj_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_prjb
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mlp_fc1_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc1w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mlp_fc1_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc1b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mlp_fc2_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc2w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mlp_fc2_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc2b
    jmp     .cl_unknown

.cl_hf_mrg:
    add     r12, rax
    sub     r13, rax
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mrg_norm_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_mnw
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mrg_norm_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_mnb
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mrg_fc1_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m1w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mrg_fc1_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m1b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mrg_fc2_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m2w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mrg_fc2_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m2b
    jmp     .cl_unknown

.cl_gguf_v:
    add     r12, rax
    sub     r13, rax
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_blk_dot]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .cl_gguf_blk
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_patch_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_patch_w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_patch_w1]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_patch_w1
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_patch_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_patch_b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_pos_embd]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_pos_embed
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_post_ln_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_mnw
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_v_post_ln_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_mnb
    jmp     .cl_unknown

.cl_gguf_blk:
    add     r12, rax
    sub     r13, rax
    call    _vis_parse_blk_num
    test    eax, eax
    js      .cl_unknown
    mov     [r14], eax
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_ln1_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n1w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_ln1_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n1b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_ln2_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n2w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_ln2_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_n2b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_qkv_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_qkvw
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_qkv_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_qkvb
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_out_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_prjw
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_out_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_prjb
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_up_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc1w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_up_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc1b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_dn_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc2w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_g_dn_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_fc2b
    jmp     .cl_unknown

.cl_gguf_mm:
    add     r12, rax
    sub     r13, rax
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mm_0_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m1w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mm_0_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m1b
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mm_2_w]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m2w
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel vis_s_mm_2_b]
    call    _vis_streq_n
    test    eax, eax
    jnz     .cl_ret_m2b
    jmp     .cl_unknown

.cl_ret_patch_w:  mov eax, VIS_TK_PATCH_W
                  jmp .cl_ok_kind
.cl_ret_patch_w1: mov eax, VIS_TK_PATCH_W1
                  jmp .cl_ok_kind
.cl_ret_patch_b:  mov eax, VIS_TK_PATCH_B
                  jmp .cl_ok_kind
.cl_ret_pos_embed:mov eax, VIS_TK_POS_EMBED
                  jmp .cl_ok_kind
.cl_ret_n1w:      mov eax, VIS_TK_BLK_NORM1_W
                  jmp .cl_ok_kind
.cl_ret_n1b:      mov eax, VIS_TK_BLK_NORM1_B
                  jmp .cl_ok_kind
.cl_ret_n2w:      mov eax, VIS_TK_BLK_NORM2_W
                  jmp .cl_ok_kind
.cl_ret_n2b:      mov eax, VIS_TK_BLK_NORM2_B
                  jmp .cl_ok_kind
.cl_ret_qkvw:     mov eax, VIS_TK_BLK_QKV_W
                  jmp .cl_ok_kind
.cl_ret_qkvb:     mov eax, VIS_TK_BLK_QKV_B
                  jmp .cl_ok_kind
.cl_ret_prjw:     mov eax, VIS_TK_BLK_PROJ_W
                  jmp .cl_ok_kind
.cl_ret_prjb:     mov eax, VIS_TK_BLK_PROJ_B
                  jmp .cl_ok_kind
.cl_ret_fc1w:     mov eax, VIS_TK_BLK_FC1_W
                  jmp .cl_ok_kind
.cl_ret_fc1b:     mov eax, VIS_TK_BLK_FC1_B
                  jmp .cl_ok_kind
.cl_ret_fc2w:     mov eax, VIS_TK_BLK_FC2_W
                  jmp .cl_ok_kind
.cl_ret_fc2b:     mov eax, VIS_TK_BLK_FC2_B
                  jmp .cl_ok_kind
.cl_ret_mnw:      mov eax, VIS_TK_MRG_NORM_W
                  jmp .cl_ok_kind
.cl_ret_mnb:      mov eax, VIS_TK_MRG_NORM_B
                  jmp .cl_ok_kind
.cl_ret_m1w:      mov eax, VIS_TK_MRG_FC1_W
                  jmp .cl_ok_kind
.cl_ret_m1b:      mov eax, VIS_TK_MRG_FC1_B
                  jmp .cl_ok_kind
.cl_ret_m2w:      mov eax, VIS_TK_MRG_FC2_W
                  jmp .cl_ok_kind
.cl_ret_m2b:      mov eax, VIS_TK_MRG_FC2_B
.cl_ok_kind:
    mov     [r15], eax
    xor     eax, eax
    jmp     .cl_ret
.cl_unknown:
    mov     eax, VIS_ERR_UNKNOWN_TENSOR
    jmp     .cl_ret
.cl_einval:
    mov     eax, VIS_ERR_INVALID
.cl_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: _vis_parse_blk_num(r12=ptr, r13=len) -> advances r12/r13 past "<N>.", eax=N (0..26) or -1
_vis_parse_blk_num:
    xor     eax, eax
    xor     ecx, ecx
.pbn_lp:
    cmp     rcx, r13
    jae     .pbn_bad
    movzx   edx, byte [r12 + rcx]
    cmp     dl, '.'
    je      .pbn_dot
    sub     edx, '0'
    cmp     edx, 9
    ja      .pbn_bad
    imul    eax, eax, 10
    add     eax, edx
    cmp     eax, VIS_NUM_BLOCKS
    jae     .pbn_bad
    inc     ecx
    jmp     .pbn_lp
.pbn_dot:
    test    ecx, ecx
    jz      .pbn_bad
    inc     ecx                         ; consume '.'
    add     r12, rcx
    sub     r13, rcx
    ret
.pbn_bad:
    mov     eax, -1
    ret

; ============================================================================
; Internal: Copy/Convert Tensor Into Pre-Padded Contiguous Arena Slot
; ============================================================================
; _vis_convert_to_f32(rdi=dst_f32, rsi=src, rdx=count, ecx=src_dtype)
_vis_convert_to_f32:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    test    r13, r13
    jz      .c32_done
    cmp     r14d, VIS_DT_F32
    je      .c32_raw
    xor     ecx, ecx
.c32_lp:
    mov     rdi, r12
    mov     rsi, rcx
    mov     edx, r14d
    push    rcx
    call    _vis_load_elem_f32
    pop     rcx
    movss   [rbx + rcx*4], xmm0
    inc     rcx
    cmp     rcx, r13
    jb      .c32_lp
    jmp     .c32_done
.c32_raw:
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [r13*4]
    call    _vis_memcpy
.c32_done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; _vis_convert_to_f16(rdi=dst_f16, rsi=src, rdx=count, ecx=src_dtype)
_vis_convert_to_f16:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    test    r13, r13
    jz      .c16_done
    cmp     r14d, VIS_DT_BF16
    je      .c16_bf16
    cmp     r14d, VIS_DT_F16
    je      .c16_raw
    ; F32 -> clamped FP16
    xor     ecx, ecx
.c16_f32_lp:
    mov     edi, [r12 + rcx*4]
    push    rcx
    call    _vis_f32bits_to_f16
    pop     rcx
    mov     [rbx + rcx*2], ax
    inc     rcx
    cmp     rcx, r13
    jb      .c16_f32_lp
    jmp     .c16_done
.c16_bf16:
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    vis_bf16_buf_to_f16
    jmp     .c16_done
.c16_raw:
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [r13*2]
    call    _vis_memcpy
.c16_done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; _vis_store_tensor(
;     rdi = VisWeights *w,
;     esi = kind (1..22),
;     edx = block (0..26),
;     rcx = const void *src,
;     r8  = uint64_t src_bytes,
;     r9d = src_dtype (0=BF16, 1=F16, 2=F32)
; ) -> eax = VIS_OK or error
; Internal: _vis_global_kind_bit(edi = kind) -> eax = bitmask (0 if not a global/merger kind)
_vis_global_kind_bit:
    cmp     edi, VIS_TK_PATCH_W
    jb      .gkb_none
    cmp     edi, VIS_TK_POS_EMBED
    ja      .gkb_mrg
    lea     ecx, [edi - 1]
    mov     eax, 1
    shl     eax, cl
    ret
.gkb_mrg:
    cmp     edi, VIS_TK_MRG_NORM_W
    jb      .gkb_none
    cmp     edi, VIS_TK_MRG_FC2_B
    ja      .gkb_none
    lea     ecx, [edi - 13]             ; 17..22 -> bits 4..9
    mov     eax, 1
    shl     eax, cl
    ret
.gkb_none:
    xor     eax, eax
    ret

; Internal: _vis_check_tensor_shape(edi = kind, esi = is_gguf, edx = ndims, rcx = const u64 *dims)
;   -> eax = VIS_OK (0) or VIS_ERR_MISMATCH (-6)
_vis_check_tensor_shape:
    test    rcx, rcx
    jz      .cs_bad
    cmp     edi, VIS_TK_PATCH_W
    jb      .cs_bad
    cmp     edi, VIS_TK_MRG_FC2_B
    ja      .cs_bad
    cmp     edi, VIS_TK_PATCH_W
    je      .cs_patch_w
    cmp     edi, VIS_TK_PATCH_W1
    je      .cs_patch_w1

    lea     r11, [rel vis_shape_tbl]
    mov     eax, edi
    imul    eax, eax, 12
    mov     r8d, [r11 + rax + 0]        ; expected ndims (1 or 2)
    mov     r9d, [r11 + rax + 4]        ; d0_st (zero-extended)
    mov     r10d, [r11 + rax + 8]       ; d1_st (zero-extended)
    cmp     edx, r8d
    jne     .cs_bad
    cmp     r8d, 1
    je      .cs_1d
    test    esi, esi
    jz      .cs_2d_cmp
    xchg    r9, r10                     ; GGUF stores [in, out] (reversed vs safetensors [out, in])
.cs_2d_cmp:
    cmp     qword [rcx + 0], r9
    jne     .cs_bad
    cmp     qword [rcx + 8], r10
    jne     .cs_bad
    xor     eax, eax
    ret
.cs_1d:
    cmp     qword [rcx + 0], r9
    jne     .cs_bad
    xor     eax, eax
    ret

.cs_patch_w:
    test    esi, esi
    jnz     .cs_pw_gguf
    ; Safetensors: strictly 5D [1152, 3, 2, 16, 16]
    cmp     edx, 5
    jne     .cs_bad
    cmp     qword [rcx + 0], VIS_D_V
    jne     .cs_bad
    cmp     qword [rcx + 8], 3
    jne     .cs_bad
    cmp     qword [rcx + 16], VIS_TEMPORAL_PATCH
    jne     .cs_bad
    cmp     qword [rcx + 24], VIS_PATCH_SIZE
    jne     .cs_bad
    cmp     qword [rcx + 32], VIS_PATCH_SIZE
    jne     .cs_bad
    xor     eax, eax
    ret
.cs_pw_gguf:
    ; GGUF: either 4D split [16, 16, 3, 1152] or 5D interleaved [16, 16, 2, 3, 1152]
    cmp     edx, 4
    je      .cs_gg_4d
    cmp     edx, 5
    jne     .cs_bad
    cmp     qword [rcx + 0], VIS_PATCH_SIZE
    jne     .cs_bad
    cmp     qword [rcx + 8], VIS_PATCH_SIZE
    jne     .cs_bad
    cmp     qword [rcx + 16], VIS_TEMPORAL_PATCH
    jne     .cs_bad
    cmp     qword [rcx + 24], 3
    jne     .cs_bad
    cmp     qword [rcx + 32], VIS_D_V
    jne     .cs_bad
    xor     eax, eax
    ret
.cs_patch_w1:
    ; Split temporal t=1 weight is GGUF-only: strictly 4D [16, 16, 3, 1152]
    test    esi, esi
    jz      .cs_bad
    cmp     edx, 4
    jne     .cs_bad
.cs_gg_4d:
    cmp     qword [rcx + 0], VIS_PATCH_SIZE
    jne     .cs_bad
    cmp     qword [rcx + 8], VIS_PATCH_SIZE
    jne     .cs_bad
    cmp     qword [rcx + 16], 3
    jne     .cs_bad
    cmp     qword [rcx + 24], VIS_D_V
    jne     .cs_bad
    xor     eax, eax
    ret
.cs_bad:
    mov     eax, VIS_ERR_MISMATCH
    ret

; int vis_weights_is_complete(rdi = const VisWeights *w) -> eax = 1 if every mandatory slot loaded, else 0
vis_weights_is_complete:
    test    rdi, rdi
    jz      .wic_no
    mov     eax, [rdi + VW_GLOBAL_MASK]
    and     eax, VIS_GLOBAL_MAND_MASK
    cmp     eax, VIS_GLOBAL_MAND_MASK
    jne     .wic_no
    cmp     dword [rdi + VW_PATCH_FOLDED], 1
    jne     .wic_no
    xor     ecx, ecx
.wic_blk_lp:
    cmp     ecx, VIS_NUM_BLOCKS
    jae     .wic_yes
    cmp     word [rdi + VW_BLK_MASKS + rcx*2], VIS_BLK_ALL_MASK
    jne     .wic_no
    inc     ecx
    jmp     .wic_blk_lp
.wic_yes:
    mov     eax, 1
    ret
.wic_no:
    xor     eax, eax
    ret

; Internal: _vis_store_tensor(
;     rdi = VisWeights *w,
;     esi = kind, edx = block, rcx = src_ptr, r8 = src_bytes, r9d = src_dtype
; ) -> eax = VIS_OK or error
_vis_store_tensor:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32                     ; [0]=dtype,[4]=ebw,[8]=tmp,[16]=kind,[20]=block (16B aligned)
    mov     rbx, rdi                    ; VisWeights *w
    mov     r12d, esi                   ; kind
    mov     r13d, edx                   ; block
    mov     r14, rcx                    ; src
    mov     r15, r8                     ; src_bytes
    mov     [rsp], r9d                  ; src_dtype
    mov     [rsp + 16], esi             ; preserved kind (r12 clobbered in fc2w loop)
    mov     [rsp + 20], edx             ; preserved block (r13 clobbered in fc2w loop)

    ; Element byte width: 4 if F32 else 2
    mov     eax, 2
    cmp     r9d, VIS_DT_F32
    jne     .st_ebw
    mov     eax, 4
.st_ebw:
    mov     [rsp + 4], eax              ; elem_bytes
    mov     r8, [rbx + VW_PTR]          ; arena base ptr
    test    r8, r8
    jz      .st_einval
    mov     [rsp + 8], r8

    ; Compute block base if kind in [5..16]
    cmp     r12d, VIS_TK_BLK_NORM1_W
    jb      .st_global_chk
    cmp     r12d, VIS_TK_BLK_FC2_B
    ja      .st_merger_chk

    ; Reject out-of-range block index or duplicate block+kind slot load
    cmp     r13d, VIS_NUM_BLOCKS
    jae     .st_einval
    lea     ecx, [r12d - VIS_TK_BLK_NORM1_W]
    mov     eax, 1
    shl     eax, cl
    test    [rbx + VW_BLK_MASKS + r13*2], ax
    jnz     .st_emismatch

    imul    rax, r13, VIS_BLK_STRIDE
    add     rax, VIS_GLOBAL_SIZE
    add     r8, rax                     ; r8 = block slice base in arena

    cmp     r12d, VIS_TK_BLK_NORM1_W
    je      .st_b_n1w
    cmp     r12d, VIS_TK_BLK_NORM1_B
    je      .st_b_n1b
    cmp     r12d, VIS_TK_BLK_NORM2_W
    je      .st_b_n2w
    cmp     r12d, VIS_TK_BLK_NORM2_B
    je      .st_b_n2b
    cmp     r12d, VIS_TK_BLK_QKV_W
    je      .st_b_qkvw
    cmp     r12d, VIS_TK_BLK_QKV_B
    je      .st_b_qkvb
    cmp     r12d, VIS_TK_BLK_PROJ_W
    je      .st_b_prjw
    cmp     r12d, VIS_TK_BLK_PROJ_B
    je      .st_b_prjb
    cmp     r12d, VIS_TK_BLK_FC1_W
    je      .st_b_fc1w
    cmp     r12d, VIS_TK_BLK_FC1_B
    je      .st_b_fc1b
    cmp     r12d, VIS_TK_BLK_FC2_W
    je      .st_b_fc2w
    ; VIS_TK_BLK_FC2_B
    lea     rdi, [r8 + VIS_BLK_FC2_B]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32

.st_b_n1w:
    lea     rdi, [r8 + VIS_BLK_NORM1_W]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32
.st_b_n1b:
    lea     rdi, [r8 + VIS_BLK_NORM1_B]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32
.st_b_n2w:
    lea     rdi, [r8 + VIS_BLK_NORM2_W]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32
.st_b_n2b:
    lea     rdi, [r8 + VIS_BLK_NORM2_B]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32
.st_b_prjb:
    lea     rdi, [r8 + VIS_BLK_PROJ_B]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32
.st_b_qkvb:
    ; [3456] -> FP32 [3584] (zero-padded 3456..3583)
    lea     rdi, [r8 + VIS_BLK_QKV_B]
    mov     rdx, VIS_QKV_REAL
    mov     rax, (VIS_QKV_PAD - VIS_QKV_REAL) * 4
    jmp     .st_do_f32_pad
.st_b_fc1b:
    ; [4304] -> FP32 [4352] (zero-padded 4304..4351)
    lea     rdi, [r8 + VIS_BLK_FC1_B]
    mov     rdx, VIS_F_V_REAL
    mov     rax, (VIS_F_V_PAD - VIS_F_V_REAL) * 4
    jmp     .st_do_f32_pad
.st_b_qkvw:
    ; [3456, 1152] -> FP16 [3584, 1152] (rows 3456..3583 zero-padded)
    lea     rdi, [r8 + VIS_BLK_QKV_W]
    mov     rdx, (VIS_QKV_REAL * VIS_D_V)
    mov     rax, ((VIS_QKV_PAD - VIS_QKV_REAL) * VIS_D_V * 2)
    jmp     .st_do_f16_pad
.st_b_prjw:
    lea     rdi, [r8 + VIS_BLK_PROJ_W]
    mov     rdx, (VIS_D_V * VIS_D_V)
    xor     eax, eax
    jmp     .st_do_f16_pad
.st_b_fc1w:
    ; [4304, 1152] -> FP16 [4352, 1152] (rows 4304..4351 zero-padded)
    lea     rdi, [r8 + VIS_BLK_FC1_W]
    mov     rdx, (VIS_F_V_REAL * VIS_D_V)
    mov     rax, ((VIS_F_V_PAD - VIS_F_V_REAL) * VIS_D_V * 2)
    jmp     .st_do_f16_pad

.st_b_fc2w:
    ; [1152, 4304] -> strided FP16 [1152, 4352] (cols 4304..4351 zeroed per row!)
    mov     eax, [rsp + 4]
    imul    rax, rax, (VIS_D_V * VIS_F_V_REAL)
    cmp     r15, rax
    jne     .st_ebounds
    lea     r12, [r8 + VIS_BLK_FC2_W]   ; dst row ptr
    xor     r13d, r13d                  ; row = 0..1151
    mov     eax, [rsp + 4]
    imul    rax, rax, VIS_F_V_REAL      ; src row byte stride (preserve r15=src_bytes!)
    mov     [rsp + 8], rax
.st_fc2_row:
    cmp     r13d, VIS_D_V
    jae     .st_done_ok
    mov     rdi, r12
    mov     rsi, r14
    mov     rdx, VIS_F_V_REAL
    mov     ecx, [rsp]
    call    _vis_convert_to_f16
    ; Zero trailing 48 FP16 cols (96 bytes)
    lea     rdi, [r12 + VIS_F_V_REAL*2]
    mov     esi, (VIS_F_V_PAD - VIS_F_V_REAL) * 2
    call    _vis_memset_zero
    add     r12, (VIS_F_V_PAD * 2)
    add     r14, [rsp + 8]
    inc     r13d
    jmp     .st_fc2_row

.st_global_chk:
    mov     edi, r12d
    call    _vis_global_kind_bit
    test    eax, eax
    jz      .st_einval
    test    [rbx + VW_GLOBAL_MASK], eax
    jnz     .st_emismatch
.st_global:
    cmp     r12d, VIS_TK_PATCH_W
    je      .st_g_patch_w
    cmp     r12d, VIS_TK_PATCH_B
    je      .st_g_patch_b
    cmp     r12d, VIS_TK_POS_EMBED
    je      .st_g_pos
    jmp     .st_einval

.st_g_patch_w:
    ; HF interleaved [1152, 3, 2, 16, 16] = 1152 * 1536 elems
    mov     eax, [rsp + 4]
    imul    rax, rax, (VIS_D_V * VIS_PATCH_DIM_FOLDED * 2)
    cmp     r15, rax
    jne     .st_ebounds
    lea     rdi, [r8 + VIS_OFF_PATCH_W]
    mov     rsi, r14
    xor     edx, edx                    ; interleaved mode
    mov     ecx, [rsp]
    mov     r8d, VIS_D_V
    call    vis_fold_temporal_patch_embd
    test    eax, eax
    jnz     .st_ret
    mov     dword [rbx + VW_PATCH_FOLDED], 1
    jmp     .st_done_ok

.st_g_patch_b:
    lea     rdi, [r8 + VIS_OFF_PATCH_B]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32

.st_g_pos:
    lea     rdi, [r8 + VIS_OFF_POS_EMBED]
    mov     rdx, (VIS_NUM_POS_EMBED * VIS_D_V)
    jmp     .st_do_f32

.st_merger_chk:
    mov     edi, r12d
    call    _vis_global_kind_bit
    test    eax, eax
    jz      .st_einval
    test    [rbx + VW_GLOBAL_MASK], eax
    jnz     .st_emismatch
.st_merger:
    add     r8, VIS_MERGER_BASE_OFF
    cmp     r12d, VIS_TK_MRG_NORM_W
    je      .st_m_nw
    cmp     r12d, VIS_TK_MRG_NORM_B
    je      .st_m_nb
    cmp     r12d, VIS_TK_MRG_FC1_W
    je      .st_m_1w
    cmp     r12d, VIS_TK_MRG_FC1_B
    je      .st_m_1b
    cmp     r12d, VIS_TK_MRG_FC2_W
    je      .st_m_2w
    ; VIS_TK_MRG_FC2_B
    lea     rdi, [r8 + VIS_MRG_FC2_B]
    mov     rdx, VIS_OUT_DIM
    jmp     .st_do_f32
.st_m_nw:
    lea     rdi, [r8 + VIS_MRG_NORM_W]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32
.st_m_nb:
    lea     rdi, [r8 + VIS_MRG_NORM_B]
    mov     rdx, VIS_D_V
    jmp     .st_do_f32
.st_m_1b:
    lea     rdi, [r8 + VIS_MRG_FC1_B]
    mov     rdx, VIS_MERGER_IN
    jmp     .st_do_f32
.st_m_1w:
    lea     rdi, [r8 + VIS_MRG_FC1_W]
    mov     rdx, (VIS_MERGER_IN * VIS_MERGER_IN)
    xor     eax, eax
    jmp     .st_do_f16_pad
.st_m_2w:
    lea     rdi, [r8 + VIS_MRG_FC2_W]
    mov     rdx, (VIS_OUT_DIM * VIS_MERGER_IN)
    xor     eax, eax
    jmp     .st_do_f16_pad

.st_do_f32:
    xor     eax, eax
.st_do_f32_pad:
    ; rdi=dst, r14=src, rdx=elem_count, rax=pad_zero_bytes
    push    rax
    push    rdi
    push    rdx
    mov     ecx, [rsp + 24 + 4]         ; elem_bytes
    imul    rcx, rdx
    cmp     r15, rcx
    jne     .st_pop3_ebounds
    mov     rsi, r14
    mov     ecx, [rsp + 24]             ; src_dtype
    call    _vis_convert_to_f32
    pop     rdx
    pop     rdi
    pop     rsi                         ; pad_zero_bytes
    test    rsi, rsi
    jz      .st_done_ok
    lea     rdi, [rdi + rdx*4]
    call    _vis_memset_zero
    jmp     .st_done_ok

.st_do_f16_pad:
    push    rax
    push    rdi
    push    rdx
    mov     ecx, [rsp + 24 + 4]         ; elem_bytes
    imul    rcx, rdx
    cmp     r15, rcx
    jne     .st_pop3_ebounds
    mov     rsi, r14
    mov     ecx, [rsp + 24]             ; src_dtype
    call    _vis_convert_to_f16
    pop     rdx
    pop     rdi
    pop     rsi                         ; pad_zero_bytes
    test    rsi, rsi
    jz      .st_done_ok
    lea     rdi, [rdi + rdx*2]
    call    _vis_memset_zero
    jmp     .st_done_ok

.st_pop3_ebounds:
    add     rsp, 24
.st_ebounds:
    mov     eax, VIS_ERR_BOUNDS
    jmp     .st_ret
.st_emismatch:
    mov     eax, VIS_ERR_MISMATCH
    jmp     .st_ret
.st_einval:
    mov     eax, VIS_ERR_INVALID
    jmp     .st_ret
.st_done_ok:
    mov     edi, [rsp + 16]             ; preserved kind
    cmp     edi, VIS_TK_BLK_NORM1_W
    jb      .st_mark_glob
    cmp     edi, VIS_TK_BLK_FC2_B
    ja      .st_mark_glob
    mov     edx, [rsp + 20]             ; preserved block (0..26)
    lea     ecx, [edi - VIS_TK_BLK_NORM1_W]
    mov     eax, 1
    shl     eax, cl
    or      [rbx + VW_BLK_MASKS + rdx*2], ax
    mov     ecx, edx
    mov     eax, 1
    shl     eax, cl
    or      [rbx + VW_BLOCKS_MASK], eax
    jmp     .st_marked
.st_mark_glob:
    call    _vis_global_kind_bit
    or      [rbx + VW_GLOBAL_MASK], eax
.st_marked:
    inc     dword [rbx + VW_TENSORS_LOADED]
    add     [rbx + VW_TOTAL_SRC_BYTES], r15
    xor     eax, eax
.st_ret:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: Raw Linux File Open + Fstat + Mmap (Read-Only)
; ============================================================================
; _vis_mmap_ro(rdi=path, rsi=&out_ptr, rdx=&out_size) -> eax=VIS_OK or VIS_ERR_IO
_vis_mmap_ro:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 160                    ; struct stat (144 bytes)
    mov     r12, rsi
    mov     r13, rdx
    mov     qword [r12], 0
    mov     qword [r13], 0

    mov     rsi, rdi                    ; path
    mov     edi, VIS_AT_FDCWD
    mov     edx, VIS_O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .mr_eio
    mov     rbx, rax                    ; fd

    mov     rdi, rbx
    mov     rsi, rsp
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .mr_close_eio
    mov     rax, [rsp + VIS_STAT_ST_SIZE_OFF]
    test    rax, rax
    jle     .mr_close_eio
    mov     [r13], rax

    xor     edi, edi
    mov     rsi, rax
    mov     edx, VIS_PROT_READ
    mov     r10d, VIS_MAP_PRIVATE
    mov     r8, rbx
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    push    rax
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    pop     rax
    cmp     rax, -4095
    jae     .mr_eio
    mov     [r12], rax
    xor     eax, eax
    jmp     .mr_ret
.mr_close_eio:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
.mr_eio:
    mov     eax, VIS_ERR_IO
.mr_ret:
    add     rsp, 160
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: Ensure VisWeights host arena is allocated (lazy init on first load)
_vis_ensure_arena:
    push    rbx
    mov     rbx, rdi
    cmp     qword [rbx + VW_PTR], 0
    jne     .ea_ok
    mov     rdi, VIS_ARENA_TOTAL_BYTES
    lea     rsi, [rbx + VW_ARENA]
    call    vis_alloc_pinned_numa0
    test    eax, eax
    jnz     .ea_ret
    mov     dword [rbx + VW_NUM_BLOCKS], VIS_NUM_BLOCKS
    mov     dword [rbx + VW_HIDDEN_SIZE], VIS_D_V
    mov     dword [rbx + VW_INTERM_SIZE], VIS_F_V_REAL
    mov     dword [rbx + VW_OUT_HIDDEN_SIZE], VIS_OUT_DIM
    mov     qword [rbx + VW_ARENA_BYTES], VIS_ARENA_TOTAL_BYTES
.ea_ok:
    xor     eax, eax
.ea_ret:
    pop     rbx
    ret

; ============================================================================
; Internal: Minimal Zero-Libc JSON Scanner Helpers
; ============================================================================
; _vis_json_skip_ws(rdi=cur, rsi=end) -> rax=new_cur
_vis_json_skip_ws:
    mov     rax, rdi
.jws_lp:
    cmp     rax, rsi
    jae     .jws_done
    movzx   r10d, byte [rax]
    cmp     r10b, ' '
    je      .jws_inc
    cmp     r10b, 9
    je      .jws_inc
    cmp     r10b, 10
    je      .jws_inc
    cmp     r10b, 13
    je      .jws_inc
    ret
.jws_inc:
    inc     rax
    jmp     .jws_lp
.jws_done:
    ret

; _vis_json_read_str(rdi=cur, rsi=end, rdx=&str_ptr, rcx=&str_len) -> rax=next_cur or 0
_vis_json_read_str:
    call    _vis_json_skip_ws
    cmp     rax, rsi
    jae     .jrs_fail
    cmp     byte [rax], '"'
    jne     .jrs_fail
    inc     rax
    mov     [rdx], rax
    mov     r8, rax
.jrs_lp:
    cmp     rax, rsi
    jae     .jrs_fail
    movzx   r9d, byte [rax]
    cmp     r9b, '\'
    je      .jrs_esc
    cmp     r9b, '"'
    je      .jrs_end
    inc     rax
    jmp     .jrs_lp
.jrs_esc:
    add     rax, 2
    jmp     .jrs_lp
.jrs_end:
    mov     r9, rax
    sub     r9, r8
    mov     [rcx], r9
    inc     rax
    ret
.jrs_fail:
    xor     eax, eax
    ret

; _vis_json_read_u64(rdi=cur, rsi=end, rdx=&val) -> rax=next_cur or 0
_vis_json_read_u64:
    call    _vis_json_skip_ws
    cmp     rax, rsi
    jae     .jru_fail
    xor     r8, r8
    xor     r9d, r9d
.jru_lp:
    cmp     rax, rsi
    jae     .jru_done
    movzx   ecx, byte [rax]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .jru_done
    mov     r10, 1844674407370955161    ; (2^64 - 1) / 10
    cmp     r8, r10
    ja      .jru_fail
    imul    r8, r8, 10
    movzx   rcx, cl
    add     r8, rcx
    jc      .jru_fail
    inc     r9d
    inc     rax
    jmp     .jru_lp
.jru_done:
    test    r9d, r9d
    jz      .jru_fail
    mov     [rdx], r8
    ret
.jru_fail:
    xor     eax, eax
    ret

; _vis_json_skip_val(rdi=cur, rsi=end) -> rax=next_cur or 0 (handles nested {}, [], "", prims)
_vis_json_skip_val:
    call    _vis_json_skip_ws
    cmp     rax, rsi
    jae     .jsv_fail
    movzx   ecx, byte [rax]
    cmp     cl, '"'
    je      .jsv_str
    cmp     cl, '{'
    je      .jsv_nest
    cmp     cl, '['
    je      .jsv_nest
    ; Primitive: scan until , } ] or whitespace
.jsv_prim:
    cmp     rax, rsi
    jae     .jsv_ok
    movzx   ecx, byte [rax]
    cmp     cl, ','
    je      .jsv_ok
    cmp     cl, '}'
    je      .jsv_ok
    cmp     cl, ']'
    je      .jsv_ok
    cmp     cl, ' '
    jbe     .jsv_ok
    inc     rax
    jmp     .jsv_prim
.jsv_str:
    inc     rax
.jsv_str_lp:
    cmp     rax, rsi
    jae     .jsv_fail
    movzx   ecx, byte [rax]
    cmp     cl, '\'
    je      .jsv_str_esc
    cmp     cl, '"'
    je      .jsv_str_done
    inc     rax
    jmp     .jsv_str_lp
.jsv_str_esc:
    add     rax, 2
    jmp     .jsv_str_lp
.jsv_str_done:
    inc     rax
    ret
.jsv_nest:
    xor     edx, edx                    ; depth
    xor     r8d, r8d                    ; in_str
.jsv_n_lp:
    cmp     rax, rsi
    jae     .jsv_fail
    movzx   ecx, byte [rax]
    test    r8d, r8d
    jnz     .jsv_n_instr
    cmp     cl, '"'
    je      .jsv_n_q
    cmp     cl, '{'
    je      .jsv_n_inc
    cmp     cl, '['
    je      .jsv_n_inc
    cmp     cl, '}'
    je      .jsv_n_dec
    cmp     cl, ']'
    je      .jsv_n_dec
    inc     rax
    jmp     .jsv_n_lp
.jsv_n_q:
    mov     r8d, 1
    inc     rax
    jmp     .jsv_n_lp
.jsv_n_instr:
    cmp     cl, '\'
    je      .jsv_n_esc
    cmp     cl, '"'
    jne     .jsv_n_i1
    xor     r8d, r8d
.jsv_n_i1:
    inc     rax
    jmp     .jsv_n_lp
.jsv_n_esc:
    add     rax, 2
    jmp     .jsv_n_lp
.jsv_n_inc:
    inc     edx
    inc     rax
    jmp     .jsv_n_lp
.jsv_n_dec:
    dec     edx
    inc     rax
    test    edx, edx
    jnz     .jsv_n_lp
.jsv_ok:
    ret
.jsv_fail:
    xor     eax, eax
    ret

; ============================================================================
; 4. Dual-Source Weight Loader: Safetensors (Single + Sharded Index) & GGUF
; ============================================================================

; int vis_load_safetensors_file(rdi = VisWeights *w, rsi = const char *path, edx = flags)
vis_load_safetensors_file:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200
    ; Stack slots (6 pushes + ret + 200 = 256B, 16B aligned):
    ;   [rsp+0]   = mapped_ptr
    ;   [rsp+8]   = file_size
    ;   [rsp+16]  = data_base
    ;   [rsp+24]  = data_size
    ;   [rsp+32]  = key_ptr
    ;   [rsp+40]  = key_len
    ;   [rsp+48]  = field_ptr
    ;   [rsp+56]  = field_len
    ;   [rsp+64]  = val_ptr
    ;   [rsp+72]  = val_len
    ;   [rsp+80]  = off_start
    ;   [rsp+88]  = off_end
    ;   [rsp+96]  = blk (u32), [rsp+100] = kind (u32)
    ;   [rsp+104] = dtype (i32), [rsp+108] = flags (u32)
    ;   [rsp+112] = has_offsets (u32), [rsp+116] = has_shape (u32)
    ;   [rsp+120] = shape_ndims (u32)
    ;   [rsp+128..191] = shape_dims[8] (u64[8])
    test    rdi, rdi
    jz      .sf_einval
    test    rsi, rsi
    jz      .sf_einval
    mov     rbx, rdi
    mov     r12, rsi
    mov     [rsp + 108], edx
    mov     [rbx + VW_FLAGS], edx

    ; Ensure Socket-0 pinned host arena exists
    mov     rdi, rbx
    call    _vis_ensure_arena
    test    eax, eax
    jnz     .sf_ret

    ; mmap .safetensors read-only
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _vis_mmap_ro
    test    eax, eax
    jnz     .sf_ret

    mov     rax, [rsp + 8]
    cmp     rax, 10
    jb      .sf_eformat
    mov     r12, [rsp + 0]
    mov     rcx, [r12]                  ; u64 header_len
    cmp     rcx, 2
    jb      .sf_eformat
    mov     rdx, rax
    sub     rdx, 8
    cmp     rcx, rdx
    ja      .sf_eformat

    lea     r14, [r12 + 8]              ; json_cur
    lea     r15, [r14 + rcx]            ; json_end
    mov     [rsp + 16], r15             ; data_base
    sub     rdx, rcx
    mov     [rsp + 24], rdx             ; data_size

    ; Expect opening '{'
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], '{'
    jne     .sf_eformat
    lea     r14, [rax + 1]

    mov     dword [rbx + VW_SOURCE_FORMAT], 1

.sf_top_lp:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    mov     r14, rax
    cmp     r14, r15
    jae     .sf_eformat
    cmp     byte [r14], '}'
    je      .sf_ok
    cmp     byte [r14], ','
    jne     .sf_read_key
    inc     r14
    jmp     .sf_top_lp

.sf_read_key:
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rsp + 32]
    lea     rcx, [rsp + 40]
    call    _vis_json_read_str
    test    rax, rax
    jz      .sf_eformat
    mov     rdi, rax
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], ':'
    jne     .sf_eformat
    lea     r14, [rax + 1]

    ; Skip "__metadata__"
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    lea     rdx, [rel vis_s_j_meta]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sf_skip_entry

    ; Classify tensor name
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    lea     rdx, [rsp + 96]
    lea     rcx, [rsp + 100]
    call    vis_classify_tensor_name
    cmp     eax, VIS_ERR_UNKNOWN_TENSOR
    je      .sf_unknown
    test    eax, eax
    jnz     .sf_unmap_ret
    cmp     dword [rsp + 100], VIS_TK_NON_VISUAL
    je      .sf_skip_entry

    ; Parse tensor object { "dtype": ..., "shape": ..., "data_offsets": [a, b] }
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], '{'
    jne     .sf_eformat
    lea     r14, [rax + 1]
    mov     dword [rsp + 104], -1       ; dtype unset
    mov     dword [rsp + 112], 0        ; has_offsets = 0
    mov     dword [rsp + 116], 0        ; has_shape = 0
    mov     dword [rsp + 120], 0        ; shape_ndims = 0

.sf_obj_lp:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    mov     r14, rax
    cmp     r14, r15
    jae     .sf_eformat
    cmp     byte [r14], '}'
    je      .sf_obj_done
    cmp     byte [r14], ','
    jne     .sf_obj_field
    inc     r14
    jmp     .sf_obj_lp

.sf_obj_field:
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rsp + 48]
    lea     rcx, [rsp + 56]
    call    _vis_json_read_str
    test    rax, rax
    jz      .sf_eformat
    mov     rdi, rax
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], ':'
    jne     .sf_eformat
    lea     r14, [rax + 1]

    ; Field == "dtype"?
    mov     rdi, [rsp + 48]
    mov     rsi, [rsp + 56]
    lea     rdx, [rel vis_s_j_dtype]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sf_parse_dtype

    ; Field == "data_offsets"?
    mov     rdi, [rsp + 48]
    mov     rsi, [rsp + 56]
    lea     rdx, [rel vis_s_j_offsets]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sf_parse_offsets

    ; Field == "shape"?
    mov     rdi, [rsp + 48]
    mov     rsi, [rsp + 56]
    lea     rdx, [rel vis_s_j_shape]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sf_parse_shape

    ; Otherwise skip unknown field value
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_val
    test    rax, rax
    jz      .sf_eformat
    mov     r14, rax
    jmp     .sf_obj_lp

.sf_parse_shape:
    cmp     dword [rsp + 116], 0
    jne     .sf_eformat
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], '['
    jne     .sf_eformat
    lea     r14, [rax + 1]
    xor     ebp, ebp                    ; ndims = 0
.sf_sh_lp:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], ']'
    je      .sf_sh_end
    test    ebp, ebp
    jz      .sf_sh_dim
    cmp     byte [rax], ','
    jne     .sf_eformat
    inc     rax
.sf_sh_dim:
    cmp     ebp, 8
    jae     .sf_emismatch
    mov     rdi, rax
    mov     rsi, r15
    lea     rdx, [rsp + 128 + rbp*8]
    call    _vis_json_read_u64
    test    rax, rax
    jz      .sf_eformat
    cmp     qword [rsp + 128 + rbp*8], 0
    je      .sf_emismatch
    inc     ebp
    mov     r14, rax
    jmp     .sf_sh_lp
.sf_sh_end:
    test    ebp, ebp
    jz      .sf_emismatch
    lea     r14, [rax + 1]
    mov     [rsp + 120], ebp
    mov     dword [rsp + 116], 1
    jmp     .sf_obj_lp

.sf_parse_dtype:
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rsp + 64]
    lea     rcx, [rsp + 72]
    call    _vis_json_read_str
    test    rax, rax
    jz      .sf_eformat
    mov     r14, rax
    mov     rdi, [rsp + 64]
    mov     rsi, [rsp + 72]
    lea     rdx, [rel vis_s_j_bf16]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sf_dt_bf16
    mov     rdi, [rsp + 64]
    mov     rsi, [rsp + 72]
    lea     rdx, [rel vis_s_j_f16]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sf_dt_f16
    mov     rdi, [rsp + 64]
    mov     rsi, [rsp + 72]
    lea     rdx, [rel vis_s_j_f32]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sf_dt_f32
    jmp     .sf_eformat
.sf_dt_bf16:
    mov     dword [rsp + 104], VIS_DT_BF16
    jmp     .sf_obj_lp
.sf_dt_f16:
    mov     dword [rsp + 104], VIS_DT_F16
    jmp     .sf_obj_lp
.sf_dt_f32:
    mov     dword [rsp + 104], VIS_DT_F32
    jmp     .sf_obj_lp

.sf_parse_offsets:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], '['
    jne     .sf_eformat
    lea     rdi, [rax + 1]
    mov     rsi, r15
    lea     rdx, [rsp + 80]
    call    _vis_json_read_u64
    test    rax, rax
    jz      .sf_eformat
    mov     rdi, rax
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], ','
    jne     .sf_eformat
    lea     rdi, [rax + 1]
    mov     rsi, r15
    lea     rdx, [rsp + 88]
    call    _vis_json_read_u64
    test    rax, rax
    jz      .sf_eformat
    mov     rdi, rax
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sf_eformat
    cmp     byte [rax], ']'
    jne     .sf_eformat
    lea     r14, [rax + 1]
    mov     dword [rsp + 112], 1
    jmp     .sf_obj_lp

.sf_obj_done:
    inc     r14                         ; consume '}'
    cmp     dword [rsp + 104], 0
    jl      .sf_eformat
    cmp     dword [rsp + 112], 0
    je      .sf_eformat
    cmp     dword [rsp + 116], 0
    je      .sf_eformat
    mov     edi, [rsp + 100]            ; kind
    xor     esi, esi                    ; is_gguf = 0 (safetensors)
    mov     edx, [rsp + 120]            ; shape_ndims
    lea     rcx, [rsp + 128]            ; shape_dims
    call    _vis_check_tensor_shape
    test    eax, eax
    jnz     .sf_unmap_ret
    mov     rax, [rsp + 80]             ; off_start
    mov     rcx, [rsp + 88]             ; off_end
    cmp     rcx, rax
    jb      .sf_ebounds
    cmp     rcx, [rsp + 24]             ; <= data_size
    ja      .sf_ebounds
    sub     rcx, rax                    ; byte_len
    add     rax, [rsp + 16]             ; src_ptr

    mov     rdi, rbx
    mov     esi, [rsp + 100]            ; kind
    mov     edx, [rsp + 96]             ; block
    mov     r8, rcx                     ; src_bytes
    mov     rcx, rax                    ; src_ptr
    mov     r9d, [rsp + 104]            ; src_dtype
    call    _vis_store_tensor
    test    eax, eax
    jnz     .sf_unmap_ret
    jmp     .sf_top_lp

.sf_unknown:
    inc     dword [rbx + VW_UNKNOWN_COUNT]
    test    dword [rsp + 108], VIS_FLAG_ALLOW_UNKNOWN
    jz      .sf_ret_unknown
.sf_skip_entry:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_val
    test    rax, rax
    jz      .sf_eformat
    mov     r14, rax
    jmp     .sf_top_lp

.sf_ret_unknown:
    mov     eax, VIS_ERR_UNKNOWN_TENSOR
    jmp     .sf_unmap_ret
.sf_ok:
    xor     eax, eax
    jmp     .sf_unmap_ret
.sf_eformat:
    mov     eax, VIS_ERR_FORMAT
    jmp     .sf_unmap_ret
.sf_emismatch:
    mov     eax, VIS_ERR_MISMATCH
    jmp     .sf_unmap_ret
.sf_ebounds:
    mov     eax, VIS_ERR_BOUNDS
.sf_unmap_ret:
    push    rax
    mov     rdi, [rsp + 8 + 0]
    mov     rsi, [rsp + 8 + 8]
    test    rdi, rdi
    jz      .sf_no_unmap
    mov     eax, SYS_munmap
    syscall
.sf_no_unmap:
    pop     rax
    jmp     .sf_ret
.sf_einval:
    mov     eax, VIS_ERR_INVALID
.sf_ret:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _vis_json_unescape(rdi=dst, rsi=src, rdx=src_len, rcx=max_out) -> rax=out_len or -1
_vis_json_unescape:
    xor     r8, r8                      ; src idx
    xor     r9, r9                      ; dst idx
.jue_lp:
    cmp     r8, rdx
    jae     .jue_done
    movzx   eax, byte [rsi + r8]
    cmp     al, '\'
    jne     .jue_put
    inc     r8
    cmp     r8, rdx
    jae     .jue_fail
    movzx   eax, byte [rsi + r8]
.jue_put:
    cmp     r9, rcx
    jae     .jue_fail
    mov     [rdi + r9], al
    inc     r9
    inc     r8
    jmp     .jue_lp
.jue_done:
    mov     rax, r9
    ret
.jue_fail:
    mov     rax, -1
    ret

; int vis_load_safetensors_dir(rdi = VisWeights *w, rsi = const char *index_or_dir, edx = flags)
; Parses model.safetensors.index.json (or <dir>/model.safetensors.index.json),
; discovers all unique shards holding visual.* keys (up to 32 shards), and loads each shard!
vis_load_safetensors_dir:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack layout (5192 B, 16-byte aligned with 6 pushes + ret = 56 B -> 5248 % 16 == 0):
    ;   [rsp+0]    = mapped_ptr, [rsp+8] = file_size
    ;   [rsp+16]   = key_ptr,    [rsp+24]= key_len
    ;   [rsp+32]   = val_ptr,    [rsp+40]= val_len
    ;   [rsp+48]   = flags (u32), [rsp+52] = dir_len (u32), [rsp+56] = n_loaded_shards (u32)
    ;   [rsp+64]   = char path_buf[1024]
    ;   [rsp+1088] = char seen_shards[32][128] (4096 bytes; up to 32 visual shards)
    sub     rsp, 5192
    test    rdi, rdi
    jz      .sd_einval
    test    rsi, rsi
    jz      .sd_einval
    mov     rbx, rdi
    mov     r12, rsi                    ; input path
    mov     [rsp + 48], edx
    mov     dword [rsp + 56], 0

    ; Try opening input path directly as index JSON
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _vis_mmap_ro
    test    eax, eax
    jz      .sd_opened_direct

    ; Build "<dir>/model.safetensors.index.json"
    xor     ecx, ecx
.sd_len1:
    cmp     byte [r12 + rcx], 0
    je      .sd_len1_done
    cmp     ecx, 890
    jae     .sd_eio
    mov     al, [r12 + rcx]
    mov     [rsp + 64 + rcx], al
    inc     ecx
    jmp     .sd_len1
.sd_len1_done:
    mov     [rsp + 52], ecx             ; dir_len
    lea     rdi, [rsp + 64 + rcx]
    lea     rsi, [rel vis_s_idx_suffix]
    mov     edx, 30                     ; includes NUL
    call    _vis_memcpy
    lea     rdi, [rsp + 64]
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _vis_mmap_ro
    test    eax, eax
    jz      .sd_have_json

    ; Fallback: "<dir>/model-vision.safetensors"
    mov     ecx, [rsp + 52]
    lea     rdi, [rsp + 64 + rcx]
    lea     rsi, [rel vis_s_single_suffix]
    mov     edx, 26
    call    _vis_memcpy
    mov     rdi, rbx
    lea     rsi, [rsp + 64]
    mov     edx, [rsp + 48]
    call    vis_load_safetensors_file
    jmp     .sd_ret

.sd_opened_direct:
    ; Extract parent directory prefix of index_or_dir into path_buf
    xor     ecx, ecx
    mov     r8d, -1                     ; last '/' index
.sd_scan_slash:
    mov     al, [r12 + rcx]
    test    al, al
    jz      .sd_slash_done
    cmp     ecx, 890
    jae     .sd_unmap_eformat
    mov     [rsp + 64 + rcx], al
    cmp     al, '/'
    jne     .sd_sl_next
    mov     r8d, ecx
.sd_sl_next:
    inc     ecx
    jmp     .sd_scan_slash
.sd_slash_done:
    cmp     r8d, 0
    jl      .sd_no_dir
    mov     [rsp + 52], r8d             ; dir_len (without trailing '/')
    jmp     .sd_have_json
.sd_no_dir:
    mov     byte [rsp + 64], '.'
    mov     dword [rsp + 52], 1

.sd_have_json:
    ; Find top-level "weight_map" object
    mov     r14, [rsp + 0]
    mov     r15, r14
    add     r15, [rsp + 8]
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sd_unmap_eformat
    cmp     byte [rax], '{'
    jne     .sd_unmap_eformat
    lea     r14, [rax + 1]

.sd_find_wm:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    mov     r14, rax
    cmp     r14, r15
    jae     .sd_unmap_eformat
    cmp     byte [r14], '}'
    je      .sd_unmap_eformat
    cmp     byte [r14], ','
    jne     .sd_wm_key
    inc     r14
    jmp     .sd_find_wm
.sd_wm_key:
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rsp + 16]
    lea     rcx, [rsp + 24]
    call    _vis_json_read_str
    test    rax, rax
    jz      .sd_unmap_eformat
    mov     rdi, rax
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sd_unmap_eformat
    cmp     byte [rax], ':'
    jne     .sd_unmap_eformat
    lea     r14, [rax + 1]
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    lea     rdx, [rel vis_s_j_weight_map]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sd_enter_wm
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_val
    test    rax, rax
    jz      .sd_unmap_eformat
    mov     r14, rax
    jmp     .sd_find_wm

.sd_enter_wm:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sd_unmap_eformat
    cmp     byte [rax], '{'
    jne     .sd_unmap_eformat
    lea     r14, [rax + 1]

.sd_wm_lp:
    mov     rdi, r14
    mov     rsi, r15
    call    _vis_json_skip_ws
    mov     r14, rax
    cmp     r14, r15
    jae     .sd_unmap_eformat
    cmp     byte [r14], '}'
    je      .sd_done_ok
    cmp     byte [r14], ','
    jne     .sd_wm_pair
    inc     r14
    jmp     .sd_wm_lp
.sd_wm_pair:
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rsp + 16]
    lea     rcx, [rsp + 24]
    call    _vis_json_read_str
    test    rax, rax
    jz      .sd_unmap_eformat
    mov     rdi, rax
    mov     rsi, r15
    call    _vis_json_skip_ws
    cmp     rax, r15
    jae     .sd_unmap_eformat
    cmp     byte [rax], ':'
    jne     .sd_unmap_eformat
    lea     rdi, [rax + 1]
    mov     rsi, r15
    lea     rdx, [rsp + 32]
    lea     rcx, [rsp + 40]
    call    _vis_json_read_str
    test    rax, rax
    jz      .sd_unmap_eformat
    mov     r14, rax

    ; Check if key starts with "model.visual." or "visual."
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    lea     rdx, [rel vis_s_model_visual]
    call    _vis_starts_with_n
    test    eax, eax
    jnz     .sd_is_vis_shard
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    lea     rdx, [rel vis_s_visual]
    call    _vis_starts_with_n
    test    eax, eax
    jz      .sd_wm_lp

.sd_is_vis_shard:
    ; Unescape shard filename into path_buf after "<dir>/" with strict 1024-B & 127-B bounds!
    mov     eax, [rsp + 52]             ; dir_len
    mov     rcx, 1022                   ; leave room for '/' + NUL
    sub     rcx, rax
    cmp     rcx, 127
    jbe     .sd_cap_ok
    mov     ecx, 127
.sd_cap_ok:
    mov     byte [rsp + 64 + rax], '/'
    lea     rdi, [rsp + 64 + rax + 1]
    mov     rsi, [rsp + 32]
    mov     rdx, [rsp + 40]
    call    _vis_json_unescape
    test    rax, rax
    jle     .sd_unmap_ebounds
    mov     [rsp + 40], rax             ; unescaped shard_len (1..127)
    mov     ecx, [rsp + 52]
    lea     rdx, [rsp + 64 + rcx + 1]   ; unescaped shard ptr inside path_buf
    mov     byte [rdx + rax], 0
    mov     [rsp + 32], rdx

    ; Check if unescaped shard filename already loaded
    xor     r13d, r13d
.sd_chk_seen:
    cmp     r13d, [rsp + 56]
    jae     .sd_load_new_shard
    mov     rax, r13
    shl     rax, 7                      ; * 128
    lea     rdx, [rsp + 1088 + rax]
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    call    _vis_streq_n
    test    eax, eax
    jnz     .sd_wm_lp                   ; already loaded
    inc     r13d
    jmp     .sd_chk_seen

.sd_load_new_shard:
    cmp     dword [rsp + 56], 32
    jae     .sd_unmap_ebounds
    ; Record shard in seen_shards[n_loaded]
    mov     eax, [rsp + 56]
    shl     eax, 7
    lea     rdi, [rsp + 1088 + rax]
    mov     rsi, [rsp + 32]
    mov     rdx, [rsp + 40]
    call    _vis_memcpy
    mov     eax, [rsp + 56]
    shl     eax, 7
    add     rax, [rsp + 40]
    mov     byte [rsp + 1088 + rax], 0
    inc     dword [rsp + 56]

    ; path_buf already holds NUL-terminated "<dir>/<unescaped_shard>"!
    mov     rdi, rbx
    lea     rsi, [rsp + 64]
    mov     edx, [rsp + 48]
    call    vis_load_safetensors_file
    test    eax, eax
    jnz     .sd_unmap_ret
    jmp     .sd_wm_lp

.sd_done_ok:
    xor     eax, eax
    jmp     .sd_unmap_ret
.sd_unmap_eformat:
    mov     eax, VIS_ERR_FORMAT
    jmp     .sd_unmap_ret
.sd_unmap_ebounds:
    mov     eax, VIS_ERR_BOUNDS
.sd_unmap_ret:
    push    rax
    mov     rdi, [rsp + 8 + 0]
    mov     rsi, [rsp + 8 + 8]
    test    rdi, rdi
    jz      .sd_no_unmap
    mov     eax, SYS_munmap
    syscall
.sd_no_unmap:
    pop     rax
    jmp     .sd_ret
.sd_eio:
    mov     eax, VIS_ERR_IO
    jmp     .sd_ret
.sd_einval:
    mov     eax, VIS_ERR_INVALID
.sd_ret:
    add     rsp, 5192
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: Skip one GGUF KV value (rdi=cur, rsi=end, edx=vtype, ecx=depth) -> rax=next_cur or 0
_vis_gguf_skip_val:
    push    rbx
    push    r12
    push    r13
    push    r14
    cmp     ecx, 16                     ; cap array recursion depth (anti-stack-overflow!)
    ja      .gsv_fail
    mov     r14d, ecx
    mov     rax, rdi
    cmp     edx, 0                      ; UINT8
    je      .gsv_1
    cmp     edx, 1                      ; INT8
    je      .gsv_1
    cmp     edx, 7                      ; BOOL
    je      .gsv_1
    cmp     edx, 2                      ; UINT16
    je      .gsv_2
    cmp     edx, 3                      ; INT16
    je      .gsv_2
    cmp     edx, 4                      ; UINT32
    je      .gsv_4
    cmp     edx, 5                      ; INT32
    je      .gsv_4
    cmp     edx, 6                      ; FLOAT32
    je      .gsv_4
    cmp     edx, 10                     ; UINT64
    je      .gsv_8
    cmp     edx, 11                     ; INT64
    je      .gsv_8
    cmp     edx, 12                     ; FLOAT64
    je      .gsv_8
    cmp     edx, 8                      ; STRING
    je      .gsv_str
    cmp     edx, 9                      ; ARRAY
    je      .gsv_arr
    jmp     .gsv_fail
.gsv_1:
    mov     rcx, 1
    jmp     .gsv_adv
.gsv_2:
    mov     rcx, 2
    jmp     .gsv_adv
.gsv_4:
    mov     rcx, 4
    jmp     .gsv_adv
.gsv_8:
    mov     rcx, 8
.gsv_adv:
    mov     rdx, rsi
    sub     rdx, rax
    cmp     rdx, rcx
    jb      .gsv_fail
    add     rax, rcx
    jmp     .gsv_ret
.gsv_str:
    mov     rdx, rsi
    sub     rdx, rax
    cmp     rdx, 8
    jb      .gsv_fail
    mov     rcx, [rax]
    add     rax, 8
    mov     rdx, rsi
    sub     rdx, rax
    cmp     rdx, rcx
    jb      .gsv_fail
    add     rax, rcx
    jmp     .gsv_ret
.gsv_arr:
    mov     rdx, rsi
    sub     rdx, rax
    cmp     rdx, 12
    jb      .gsv_fail
    mov     r12d, [rax]                 ; elem_type
    mov     r13, [rax + 4]              ; elem_count
    add     rax, 12
    ; O(1) fast path for fixed-size scalar arrays (with unsigned overflow check!)
    mov     ecx, 1
    cmp     r12d, 0
    je      .gsv_arr_fixed
    cmp     r12d, 1
    je      .gsv_arr_fixed
    cmp     r12d, 7
    je      .gsv_arr_fixed
    mov     ecx, 2
    cmp     r12d, 2
    je      .gsv_arr_fixed
    cmp     r12d, 3
    je      .gsv_arr_fixed
    mov     ecx, 4
    cmp     r12d, 4
    je      .gsv_arr_fixed
    cmp     r12d, 5
    je      .gsv_arr_fixed
    cmp     r12d, 6
    je      .gsv_arr_fixed
    mov     ecx, 8
    cmp     r12d, 10
    je      .gsv_arr_fixed
    cmp     r12d, 11
    je      .gsv_arr_fixed
    cmp     r12d, 12
    je      .gsv_arr_fixed
    ; Variable-size elements (STRING=8 or nested ARRAY=9)
    cmp     r12d, 8
    je      .gsv_arr_var
    cmp     r12d, 9
    jne     .gsv_fail
.gsv_arr_var:
    mov     rbx, rsi
    inc     r14d                        ; next recursion depth
.gsv_arr_lp:
    test    r13, r13
    jz      .gsv_ret
    mov     rdi, rax
    mov     rsi, rbx
    mov     edx, r12d
    mov     ecx, r14d
    call    _vis_gguf_skip_val
    test    rax, rax
    jz      .gsv_ret
    dec     r13
    jmp     .gsv_arr_lp
.gsv_arr_fixed:
    mov     rbx, rax                    ; cur
    mov     rax, r13                    ; elem_count
    mul     rcx                         ; rdx:rax = elem_count * elem_size
    test    rdx, rdx
    jnz     .gsv_fail
    mov     rcx, rsi
    sub     rcx, rbx                    ; remaining bytes
    cmp     rcx, rax
    jb      .gsv_fail
    add     rax, rbx
    jmp     .gsv_ret
.gsv_fail:
    xor     eax, eax
.gsv_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; int vis_load_mmproj_gguf(rdi = VisWeights *w, rsi = const char *path, edx = flags)
vis_load_mmproj_gguf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack slots (248 bytes; 6 pushes + ret + 248 = 304B, 16B aligned):
    ;   [rsp+0]   = mapped_ptr,  [rsp+8]  = file_size
    ;   [rsp+16]  = n_tensors,   [rsp+24] = n_kv
    ;   [rsp+32]  = alignment (default 32), [rsp+40] = tensor_table_start
    ;   [rsp+48]  = data_start,  [rsp+56] = flags (u32)
    ;   [rsp+64]  = patch0_ptr,  [rsp+72] = patch1_ptr
    ;   [rsp+80]  = patch0_dt (u32), [rsp+84] = patch1_dt (u32)
    ;   [rsp+88]  = patch0_bytes, [rsp+96] = patch1_bytes
    ;   [rsp+104] = blk (u32),   [rsp+108] = kind (u32)
    ;   [rsp+112] = cur_t_idx
    ;   [rsp+120] = t_name_ptr,  [rsp+128] = t_name_len
    ;   [rsp+136] = t_nelems,    [rsp+144] = t_dtype (u32), [rsp+148] = t_ebw (u32)
    ;   [rsp+152] = t_ndims (u32)
    ;   [rsp+160..223] = t_dims[8] (u64[8])
    sub     rsp, 248
    test    rdi, rdi
    jz      .gg_einval
    test    rsi, rsi
    jz      .gg_einval
    mov     rbx, rdi
    mov     r12, rsi
    mov     [rsp + 56], edx
    mov     [rbx + VW_FLAGS], edx
    mov     qword [rsp + 32], 32        ; default GGUF alignment = 32
    mov     qword [rsp + 64], 0
    mov     qword [rsp + 72], 0

    mov     rdi, rbx
    call    _vis_ensure_arena
    test    eax, eax
    jnz     .gg_ret

    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    call    _vis_mmap_ro
    test    eax, eax
    jnz     .gg_ret

    mov     r14, [rsp + 0]
    mov     r15, r14
    add     r15, [rsp + 8]
    cmp     qword [rsp + 8], 24
    jb      .gg_eformat

    ; Header: magic(4), version(4), n_tensors(8), n_kv(8)
    cmp     dword [r14], VIS_GGUF_MAGIC
    jne     .gg_eformat
    mov     eax, [r14 + 4]
    cmp     eax, 2
    jb      .gg_eformat
    cmp     eax, 3
    ja      .gg_eformat
    mov     rax, [r14 + 8]
    mov     [rsp + 16], rax             ; n_tensors
    mov     rax, [r14 + 16]
    mov     [rsp + 24], rax             ; n_kv
    add     r14, 24

    mov     dword [rbx + VW_SOURCE_FORMAT], 2

    ; --- Parse KV Metadata ---
    mov     r12, [rsp + 24]
.gg_kv_lp:
    test    r12, r12
    jz      .gg_kv_done
    mov     rax, r15
    sub     rax, r14
    cmp     rax, 12
    jb      .gg_eformat
    mov     rcx, [r14]                  ; key_len
    add     r14, 8
    mov     rax, r15
    sub     rax, r14
    cmp     rax, rcx
    jb      .gg_eformat
    mov     r13, r14                    ; key_ptr
    add     r14, rcx
    mov     rax, r15
    sub     rax, r14
    cmp     rax, 4
    jb      .gg_eformat
    mov     edx, [r14]                  ; vtype
    add     r14, 4

    ; Check interested u32/i32 metadata keys (vtype == 4 UINT32 or 5 INT32)
    cmp     edx, 4
    je      .gg_kv_int32
    cmp     edx, 5
    jne     .gg_kv_skip
.gg_kv_int32:
    mov     rax, r15
    sub     rax, r14
    cmp     rax, 4
    jb      .gg_eformat
    mov     ebp, [r14]                  ; u32/i32 val

    push    rcx
    push    rdx
    mov     rdi, r13
    mov     rsi, rcx
    lea     rdx, [rel vis_s_g_align]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c2
    test    ebp, ebp
    jle     .gg_kv_c_done
    mov     eax, ebp
    mov     [rsp + 16 + 32], rax
    jmp     .gg_kv_c_done
.gg_kv_c2:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_blk_cnt]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c3
    mov     [rbx + VW_NUM_BLOCKS], ebp
    cmp     ebp, VIS_NUM_BLOCKS
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_c3:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_embd_len]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c4
    mov     [rbx + VW_HIDDEN_SIZE], ebp
    cmp     ebp, VIS_D_V
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_c4:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_ff_len]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c5
    mov     [rbx + VW_INTERM_SIZE], ebp
    cmp     ebp, VIS_F_V_REAL
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_c5:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_proj_dim]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c6
    mov     [rbx + VW_OUT_HIDDEN_SIZE], ebp
    cmp     ebp, VIS_OUT_DIM
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_c6:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_head_cnt]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c7
    cmp     ebp, VIS_NUM_HEADS
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_c7:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_patch_sz]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c8
    cmp     ebp, VIS_PATCH_SIZE
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_c8:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_merge_sz]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c9
    cmp     ebp, VIS_MERGE_SIZE
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_c9:
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    lea     rdx, [rel vis_s_g_img_sz]
    call    _vis_streq_n
    test    eax, eax
    jz      .gg_kv_c_done
    cmp     ebp, (VIS_POS_GRID_SIDE * VIS_PATCH_SIZE)
    jne     .gg_kv_mismatch
    jmp     .gg_kv_c_done
.gg_kv_mismatch:
    pop     rdx
    pop     rcx
    jmp     .gg_emismatch
.gg_kv_c_done:
    pop     rdx
    pop     rcx
.gg_kv_skip:
    mov     rdi, r14
    mov     rsi, r15
    xor     ecx, ecx                    ; depth = 0
    call    _vis_gguf_skip_val
    test    rax, rax
    jz      .gg_eformat
    mov     r14, rax
    dec     r12
    jmp     .gg_kv_lp

.gg_kv_done:
    ; Pass 1 over tensor infos: locate data_start (aligned end of tensor info table)
    mov     [rsp + 40], r14             ; tensor_table_start
    mov     r12, [rsp + 16]             ; n_tensors
.gg_t1_lp:
    test    r12, r12
    jz      .gg_t1_done
    mov     rax, r15
    sub     rax, r14
    cmp     rax, 12
    jb      .gg_eformat
    mov     rcx, [r14]                  ; name_len
    add     r14, 8
    mov     rax, r15
    sub     rax, r14
    cmp     rax, rcx
    jb      .gg_eformat
    add     r14, rcx
    mov     rax, r15
    sub     rax, r14
    cmp     rax, 4
    jb      .gg_eformat
    mov     edx, [r14]                  ; n_dims
    add     r14, 4
    cmp     edx, 8
    ja      .gg_eformat
    mov     eax, edx
    shl     rax, 3
    add     rax, 12                     ; dims[n_dims]*8 + type(4) + offset(8)
    mov     rcx, r15
    sub     rcx, r14
    cmp     rcx, rax
    jb      .gg_eformat
    add     r14, rax
    dec     r12
    jmp     .gg_t1_lp

.gg_t1_done:
    ; data_start = align_up(r14 - mapped_ptr, alignment) + mapped_ptr
    mov     rax, r14
    sub     rax, [rsp + 0]
    mov     rcx, [rsp + 32]
    lea     rdx, [rcx - 1]
    add     rax, rdx
    jc      .gg_ebounds
    xor     edx, edx
    div     rcx
    mul     rcx
    cmp     rax, [rsp + 8]
    ja      .gg_ebounds
    add     rax, [rsp + 0]
    mov     [rsp + 48], rax             ; data_start

    ; Pass 2 over tensor infos: classify, validate bounds, load & convert!
    mov     r14, [rsp + 40]
    mov     qword [rsp + 112], 0
.gg_t2_lp:
    mov     rax, [rsp + 112]
    cmp     rax, [rsp + 16]
    jae     .gg_t2_done
    mov     rcx, [r14]                  ; name_len
    add     r14, 8
    mov     [rsp + 120], r14            ; name_ptr
    mov     [rsp + 128], rcx            ; name_len
    add     r14, rcx
    mov     ecx, [r14]                  ; n_dims (already <= 8 from Pass 1)
    add     r14, 4
    test    ecx, ecx
    jz      .gg_eformat
    mov     [rsp + 152], ecx            ; save t_ndims
    xor     r9d, r9d                    ; dim index
    mov     rax, 1                      ; nelems
.gg_dim_lp:
    test    ecx, ecx
    jz      .gg_dim_done
    mov     r8, [r14]
    test    r8, r8
    jle     .gg_ebounds                 ; reject 0 or negative dims!
    mov     [rsp + 160 + r9*8], r8      ; save t_dims[dim_idx]
    inc     r9d
    mul     r8                          ; unsigned rdx:rax = rax * dim
    test    rdx, rdx
    jnz     .gg_ebounds
    add     r14, 8
    dec     ecx
    jmp     .gg_dim_lp
.gg_dim_done:
    mov     [rsp + 136], rax            ; nelems
    mov     r12d, [r14]                 ; ggml_type
    mov     r13, [r14 + 4]              ; rel_offset
    add     r14, 12

    ; Classify tensor name FIRST so non-visual quantized tensors (e.g. Q8_0/Q4_K) skip cleanly!
    mov     rdi, [rsp + 120]
    mov     rsi, [rsp + 128]
    lea     rdx, [rsp + 104]
    lea     rcx, [rsp + 108]
    call    vis_classify_tensor_name
    cmp     eax, VIS_ERR_UNKNOWN_TENSOR
    je      .gg_unknown
    test    eax, eax
    jnz     .gg_unmap_ret
    mov     esi, [rsp + 108]
    cmp     esi, VIS_TK_NON_VISUAL
    je      .gg_t2_next

    ; Validate exact GGUF tensor dimensions against VIS_* geometry constants!
    mov     edi, esi                    ; kind
    mov     esi, 1                      ; is_gguf = 1
    mov     edx, [rsp + 152]            ; t_ndims
    lea     rcx, [rsp + 160]            ; t_dims
    call    _vis_check_tensor_shape
    test    eax, eax
    jnz     .gg_unmap_ret
    mov     esi, [rsp + 108]            ; restore kind

    ; Map ggml_type -> VIS_DT_* & elem_bytes (strict BF16/F16/F32 for visual tensors)
    cmp     r12d, VIS_GGML_TYPE_BF16
    je      .gg_dt_bf16
    cmp     r12d, VIS_GGML_TYPE_F16
    je      .gg_dt_f16
    cmp     r12d, VIS_GGML_TYPE_F32
    je      .gg_dt_f32
    jmp     .gg_eformat
.gg_dt_bf16:
    mov     dword [rsp + 144], VIS_DT_BF16
    mov     dword [rsp + 148], 2
    jmp     .gg_dt_ok
.gg_dt_f16:
    mov     dword [rsp + 144], VIS_DT_F16
    mov     dword [rsp + 148], 2
    jmp     .gg_dt_ok
.gg_dt_f32:
    mov     dword [rsp + 144], VIS_DT_F32
    mov     dword [rsp + 148], 4
.gg_dt_ok:
    ; Validate [data_start + rel_offset, + byte_len] <= file_end
    mov     rax, [rsp + 136]
    mov     ecx, [rsp + 148]
    mul     rcx                         ; unsigned rdx:rax = byte_len
    test    rdx, rdx
    jnz     .gg_ebounds
    mov     r12, rax                    ; byte_len
    mov     rax, [rsp + 48]
    add     rax, r13                    ; src_ptr
    jc      .gg_ebounds
    mov     rcx, rax
    add     rcx, r12
    jc      .gg_ebounds
    cmp     rcx, r15
    ja      .gg_ebounds
    mov     r13, rax                    ; r13 = src_ptr, r12 = byte_len
    mov     esi, [rsp + 108]            ; restore kind

    ; Defer split GGUF patch_embd.weight / .1 until end of loop so order doesn't matter!
    cmp     esi, VIS_TK_PATCH_W
    je      .gg_save_p0
    cmp     esi, VIS_TK_PATCH_W1
    je      .gg_save_p1

    mov     rdi, rbx
    mov     edx, [rsp + 104]
    mov     rcx, r13
    mov     r8, r12
    mov     r9d, [rsp + 144]
    call    _vis_store_tensor
    test    eax, eax
    jnz     .gg_unmap_ret
    jmp     .gg_t2_next

.gg_save_p0:
    cmp     qword [rsp + 64], 0
    jne     .gg_emismatch
    test    dword [rbx + VW_GLOBAL_MASK], VIS_GM_PATCH_W
    jnz     .gg_emismatch
    mov     [rsp + 64], r13
    mov     eax, [rsp + 144]
    mov     [rsp + 80], eax
    mov     [rsp + 88], r12
    jmp     .gg_t2_next
.gg_save_p1:
    cmp     qword [rsp + 72], 0
    jne     .gg_emismatch
    test    dword [rbx + VW_GLOBAL_MASK], VIS_GM_PATCH_W1
    jnz     .gg_emismatch
    mov     [rsp + 72], r13
    mov     eax, [rsp + 144]
    mov     [rsp + 84], eax
    mov     [rsp + 96], r12
    jmp     .gg_t2_next

.gg_unknown:
    inc     dword [rbx + VW_UNKNOWN_COUNT]
    test    dword [rsp + 56], VIS_FLAG_ALLOW_UNKNOWN
    jz      .gg_ret_unknown
.gg_t2_next:
    inc     qword [rsp + 112]
    jmp     .gg_t2_lp

.gg_t2_done:
    ; Fold temporal patch embedding if present!
    mov     rsi, [rsp + 64]
    test    rsi, rsi
    jnz     .gg_has_p0
    cmp     qword [rsp + 72], 0
    jne     .gg_emismatch               ; orphan patch_embd.weight.1 without weight
    jmp     .gg_ok
.gg_has_p0:
    mov     rdx, [rsp + 72]
    mov     r8, [rbx + VW_PTR]
    lea     rdi, [r8 + VIS_OFF_PATCH_W]
    test    rdx, rdx
    jz      .gg_p0_only
    ; Split GGUF temporal fold W_{t=0} + W_{t=1} (both strictly 4D [16,16,3,1152])
    mov     eax, [rsp + 80]
    cmp     eax, [rsp + 84]
    jne     .gg_eformat
    mov     ecx, 2
    cmp     eax, VIS_DT_F32
    jne     .gg_p_ebw
    mov     ecx, 4
.gg_p_ebw:
    imul    rcx, rcx, (VIS_D_V * VIS_PATCH_DIM_FOLDED)
    cmp     [rsp + 88], rcx
    jne     .gg_emismatch
    cmp     [rsp + 96], rcx
    jne     .gg_emismatch
    mov     ecx, eax
    mov     r8d, VIS_D_V
    call    vis_fold_temporal_patch_embd
    test    eax, eax
    jnz     .gg_unmap_ret
    mov     dword [rbx + VW_PATCH_FOLDED], 1
    or      dword [rbx + VW_GLOBAL_MASK], (VIS_GM_PATCH_W | VIS_GM_PATCH_W1)
    add     dword [rbx + VW_TENSORS_LOADED], 2
    mov     rax, [rsp + 88]
    add     rax, [rsp + 96]
    add     [rbx + VW_TOTAL_SRC_BYTES], rax
    jmp     .gg_ok

.gg_p0_only:
    ; Single tensor patch_embd: either 5D interleaved [16,16,2,3,1152] (folds -> complete)
    ; or 4D split [16,16,3,1152] missing weight.1 (leaves patch_folded=0 -> incomplete).
    mov     eax, [rsp + 80]
    mov     ecx, 2
    cmp     eax, VIS_DT_F32
    jne     .gg_p0_ebw
    mov     ecx, 4
.gg_p0_ebw:
    imul    r9, rcx, (VIS_D_V * VIS_PATCH_DIM_FOLDED * 2)
    cmp     [rsp + 88], r9
    je      .gg_p0_interleaved
    imul    r9, rcx, (VIS_D_V * VIS_PATCH_DIM_FOLDED)
    cmp     [rsp + 88], r9
    jne     .gg_ebounds
    mov     rdx, (VIS_D_V * VIS_PATCH_DIM_FOLDED)
    mov     ecx, eax
    call    _vis_convert_to_f16
    or      dword [rbx + VW_GLOBAL_MASK], VIS_GM_PATCH_W
    inc     dword [rbx + VW_TENSORS_LOADED]
    mov     rax, [rsp + 88]
    add     [rbx + VW_TOTAL_SRC_BYTES], rax
    jmp     .gg_ok
.gg_p0_interleaved:
    xor     edx, edx
    mov     ecx, eax
    mov     r8d, VIS_D_V
    call    vis_fold_temporal_patch_embd
    test    eax, eax
    jnz     .gg_unmap_ret
    mov     dword [rbx + VW_PATCH_FOLDED], 1
    or      dword [rbx + VW_GLOBAL_MASK], VIS_GM_PATCH_W
    inc     dword [rbx + VW_TENSORS_LOADED]
    mov     rax, [rsp + 88]
    add     [rbx + VW_TOTAL_SRC_BYTES], rax

.gg_ok:
    xor     eax, eax
    jmp     .gg_unmap_ret
.gg_ret_unknown:
    mov     eax, VIS_ERR_UNKNOWN_TENSOR
    jmp     .gg_unmap_ret
.gg_emismatch:
    mov     eax, VIS_ERR_MISMATCH
    jmp     .gg_unmap_ret
.gg_eformat:
    mov     eax, VIS_ERR_FORMAT
    jmp     .gg_unmap_ret
.gg_ebounds:
    mov     eax, VIS_ERR_BOUNDS
.gg_unmap_ret:
    push    rax
    mov     rdi, [rsp + 8 + 0]
    mov     rsi, [rsp + 8 + 8]
    test    rdi, rdi
    jz      .gg_no_unmap
    mov     eax, SYS_munmap
    syscall
.gg_no_unmap:
    pop     rax
    jmp     .gg_ret
.gg_einval:
    mov     eax, VIS_ERR_INVALID
.gg_ret:
    add     rsp, 248
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; int vis_load_auto(rdi = VisWeights *w, rsi = const char *path, edx = flags)
vis_load_auto:
    push    rbx
    push    r12
    push    r13
    ; [rsp+0..15] = 16-byte header probe, [rsp+16..159] = struct stat (144 B), [rsp+160] = fd
    sub     rsp, 176
    test    rdi, rdi
    jz      .la_einval
    test    rsi, rsi
    jz      .la_einval
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx

    mov     edi, VIS_AT_FDCWD
    mov     rsi, r12
    mov     edx, VIS_O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .la_try_dir                 ; might be directory or missing
    mov     [rsp + 160], rax            ; fd

    mov     rdi, rax
    lea     rsi, [rsp + 16]
    mov     eax, SYS_fstat
    syscall
    mov     r9, rax                     ; fstat rc

    mov     rdi, [rsp + 160]
    mov     rsi, rsp
    mov     edx, 16
    mov     eax, SYS_read
    syscall
    mov     r8, rax                     ; bytes read

    mov     rdi, [rsp + 160]
    push    r8
    push    r9
    mov     eax, SYS_close
    syscall
    pop     r9
    pop     r8

    cmp     r8, 4
    jl      .la_try_dir                 ; directory read returns EISDIR (<0)

    mov     eax, [rsp]
    cmp     eax, VIS_GGUF_MAGIC
    je      .la_gguf

    ; Unambiguous binary .safetensors check:
    ;   fstat succeeded, file_size >= 10, read >= 9, u64 header_len in [2, file_size - 8]
    ;   (JSON files begin with ASCII >= 0x09 in bytes 0..7 -> u64 >= 0x0900000000000000 >> file_size!)
    test    r9, r9
    js      .la_try_dir
    cmp     r8, 9
    jl      .la_try_dir
    mov     rax, [rsp + 16 + VIS_STAT_ST_SIZE_OFF]
    cmp     rax, 10
    jl      .la_try_dir
    sub     rax, 8
    mov     rcx, [rsp]                  ; u64 header_len
    cmp     rcx, 2
    jb      .la_try_dir
    cmp     rcx, rax
    ja      .la_try_dir

    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    vis_load_safetensors_file
    jmp     .la_ret
.la_gguf:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    vis_load_mmproj_gguf
    jmp     .la_ret
.la_try_dir:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    vis_load_safetensors_dir
    jmp     .la_ret
.la_einval:
    mov     eax, VIS_ERR_INVALID
.la_ret:
    add     rsp, 176
    pop     r13
    pop     r12
    pop     rbx
    ret

; void vis_weights_close(rdi = VisWeights *w)
vis_weights_close:
    push    rbx
    test    rdi, rdi
    jz      .wc_ret
    mov     rbx, rdi
    lea     rdi, [rbx + VW_ARENA]
    call    vis_free_pinned
    mov     rdi, rbx
    mov     esi, VW_SIZE
    call    _vis_memset_zero
.wc_ret:
    pop     rbx
    ret

; ============================================================================
; 5. 0.00 MiB Permanent VRAM Ephemeral COPY4 Layer-Streaming Planner
; ============================================================================
; int vis_plan_copy4_stream(
;     rdi = const VisWeights *w,
;     esi = uint32_t n_images,
;     edx = uint32_t total_patches,
;     rcx = uint64_t g_act_va,
;     r8d = uint32_t flags,
;     r9  = VisStreamPlan *out
; ) -> eax = VIS_OK or error
vis_plan_copy4_stream:
    push    rbx
    push    r12
    push    r13
    push    r14
    test    rdi, rdi
    jz      .cp_einval
    test    r9, r9
    jz      .cp_einval
    test    esi, esi
    jz      .cp_einval
    test    edx, edx
    jz      .cp_einval
    cmp     edx, VIS_MAX_VIT_PATCHES
    ja      .cp_patch_lim

    mov     rbx, r9                     ; out
    mov     r12, rdi                    ; w
    mov     r13, rcx                    ; g_act_va
    mov     r14d, r8d                   ; flags

    ; Zero plan header
    push    rsi
    push    rdx
    mov     rdi, rbx
    mov     esi, VSP_DESCS_OFF
    call    _vis_memset_zero
    pop     rdx
    pop     rsi

    mov     [rbx + VSP_TOTAL_PATCHES], edx
    mov     dword [rbx + VSP_NVLINK_BCAST], 1
    ; Single image -> GPU 0 solo + NVLink broadcast; multi-image -> Data-Parallel GPU 0+1
    cmp     esi, 2
    jae     .cp_dp2
    mov     dword [rbx + VSP_NUM_GPUS], 1
    mov     [rbx + VSP_GPU0_IMGS], esi
    mov     dword [rbx + VSP_GPU1_IMGS], 0
    jmp     .cp_mode
.cp_dp2:
    mov     dword [rbx + VSP_NUM_GPUS], 2
    mov     eax, esi
    inc     eax
    shr     eax, 1                      ; ceil(n_images / 2) on GPU 0
    mov     [rbx + VSP_GPU0_IMGS], eax
    sub     esi, eax                    ; floor(n_images / 2) on GPU 1
    mov     [rbx + VSP_GPU1_IMGS], esi

.cp_mode:
    test    r14d, VIS_FLAG_RESIDENT
    jnz     .cp_resident

    ; Default: 0.00 MiB permanent VRAM ephemeral COPY4 streaming!
    mov     qword [rbx + VSP_PERM_VRAM], 0
    mov     qword [rbx + VSP_SCRATCH_VRAM], VIS_ACT_PINGPONG_BYTES
    mov     dword [rbx + VSP_RESIDENT], 0

    mov     r10, [r12 + VW_PTR]         ; host_base
    test    r10, r10
    jz      .cp_einval
    lea     r11, [rbx + VSP_DESCS_OFF]  ; desc cursor
    xor     r8, r8                      ; total_dma_bytes

    ; Desc 0: Global slice (patch_embed + pos_embed, 11.82 MiB) -> Slot 0
    mov     [r11 + VCD_HOST_SRC], r10
    mov     [r11 + VCD_GPU_DST], r13
    mov     dword [r11 + VCD_N_BYTES], VIS_GLOBAL_SIZE
    mov     dword [r11 + VCD_STAGE_ID], -1
    mov     dword [r11 + VCD_SLOT], 0
    mov     dword [r11 + VCD_FLAGS], 0
    add     r8, VIS_GLOBAL_SIZE
    add     r11, VCD_SIZE

    ; Descs 1..27: 27 ViT blocks ping-ponging across Slot 0 (+0) & Slot 1 (+32 MiB)
    xor     ecx, ecx                    ; blk = 0..26
    mov     rax, VIS_GLOBAL_SIZE
.cp_blk_lp:
    lea     rdx, [r10 + rax]
    mov     [r11 + VCD_HOST_SRC], rdx
    mov     edx, ecx
    and     edx, 1                      ; slot = blk & 1
    mov     [r11 + VCD_SLOT], edx
    mov     r9, r13
    test    edx, edx
    jz      .cp_slot0
    add     r9, VIS_SLOT_STRIDE_BYTES
.cp_slot0:
    mov     [r11 + VCD_GPU_DST], r9
    mov     dword [r11 + VCD_N_BYTES], VIS_BLK_STRIDE
    mov     [r11 + VCD_STAGE_ID], ecx
    mov     dword [r11 + VCD_FLAGS], 1  ; async_prefetch behind prior block!
    add     r8, VIS_BLK_STRIDE
    add     rax, VIS_BLK_STRIDE
    add     r11, VCD_SIZE
    inc     ecx
    cmp     ecx, VIS_NUM_BLOCKS
    jb      .cp_blk_lp

    ; Desc 28: Merger Stage 1 (norm + fc1 = 40.53 MiB <= 64 MiB slice, drains blk 26)
    lea     rdx, [r10 + VIS_MERGER_BASE_OFF]
    mov     [r11 + VCD_HOST_SRC], rdx
    mov     [r11 + VCD_GPU_DST], r13
    mov     dword [r11 + VCD_N_BYTES], VIS_MRG_FC1_STAGE_BYTES
    mov     dword [r11 + VCD_STAGE_ID], 27
    mov     dword [r11 + VCD_SLOT], 0
    mov     dword [r11 + VCD_FLAGS], 2  ; drain_prev_before_copy
    add     r8, VIS_MRG_FC1_STAGE_BYTES
    add     r11, VCD_SIZE

    ; Desc 29: Merger Stage 2 (fc2 = 45.02 MiB <= 64 MiB slice, drains fc1)
    lea     rdx, [r10 + VIS_MERGER_BASE_OFF + VIS_MRG_FC1_STAGE_BYTES]
    mov     [r11 + VCD_HOST_SRC], rdx
    mov     [r11 + VCD_GPU_DST], r13
    mov     dword [r11 + VCD_N_BYTES], VIS_MRG_FC2_STAGE_BYTES
    mov     dword [r11 + VCD_STAGE_ID], 28
    mov     dword [r11 + VCD_SLOT], 0
    mov     dword [r11 + VCD_FLAGS], 2
    add     r8, VIS_MRG_FC2_STAGE_BYTES

    mov     dword [rbx + VSP_NUM_DESCS], 30
    mov     [rbx + VSP_TOTAL_DMA_BYTES], r8
    xor     eax, eax
    jmp     .cp_ret

.cp_resident:
    mov     qword [rbx + VSP_PERM_VRAM], VIS_RESIDENT_VRAM_PER_GPU
    mov     qword [rbx + VSP_SCRATCH_VRAM], 0
    mov     dword [rbx + VSP_RESIDENT], 1
    mov     dword [rbx + VSP_NUM_DESCS], 0
    mov     qword [rbx + VSP_TOTAL_DMA_BYTES], 0
    xor     eax, eax
    jmp     .cp_ret

.cp_patch_lim:
    mov     eax, VIS_ERR_PATCH_LIMIT
    jmp     .cp_ret
.cp_einval:
    mov     eax, VIS_ERR_INVALID
.cp_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 6. Smart-Resize (factor=32), Repeat-Last cu_seqlens & 3D mRoPE Planner
; ============================================================================

; int vis_smart_resize(
;     edi = uint32_t h_in,
;     esi = uint32_t w_in,
;     edx = uint32_t min_pixels (0 -> 65536),
;     ecx = uint32_t max_pixels (0 -> 16777216),
;     r8  = uint32_t *out_h,
;     r9  = uint32_t *out_w
; ) -> eax = VIS_OK or error
vis_smart_resize:
    test    edi, edi
    jz      .sr_einval
    test    esi, esi
    jz      .sr_einval
    cmp     edi, VIS_MAX_RAW_PIXELS
    ja      .sr_einval
    cmp     esi, VIS_MAX_RAW_PIXELS
    ja      .sr_einval
    test    r8, r8
    jz      .sr_einval
    test    r9, r9
    jz      .sr_einval
    test    edx, edx
    jnz     .sr_has_min
    mov     edx, VIS_DEFAULT_MIN_PIXELS
.sr_has_min:
    test    ecx, ecx
    jnz     .sr_has_max
    mov     ecx, VIS_DEFAULT_MAX_PIXELS
.sr_has_max:
    cmp     edx, ecx
    ja      .sr_einval

    ; Aspect-ratio guard (max(h,w) / min(h,w) <= 200)
    mov     eax, edi
    mov     r10d, esi
    cmp     eax, r10d
    jae     .sr_ar
    xchg    eax, r10d
.sr_ar:
    imul    r11, r10, VIS_MAX_ASPECT_RATIO
    cmp     rax, r11
    ja      .sr_einval

    ; Initial round to nearest multiple of 32: h_bar = max(32, ((h + 16) / 32) * 32)
    mov     eax, edi
    add     eax, 16
    and     eax, ~31
    cmp     eax, 32
    jae     .sr_h1_ok
    mov     eax, 32
.sr_h1_ok:
    mov     r10d, esi
    add     r10d, 16
    and     r10d, ~31
    cmp     r10d, 32
    jae     .sr_w1_ok
    mov     r10d, 32
.sr_w1_ok:

    mov     r11, rax
    imul    r11, r10                    ; h_bar * w_bar
    mov     eax, ecx                    ; zero-extend max_pixels
    cmp     r11, rax
    ja      .sr_shrink
    mov     eax, edx                    ; zero-extend min_pixels
    cmp     r11, rax
    jb      .sr_grow
    mov     [r8], r11d                  ; placeholder overwritten below
    ; Restore h_bar = r11 / r10
    mov     rax, r11
    xor     edx, edx
    div     r10
    mov     [r8], eax
    mov     [r9], r10d
    xor     eax, eax
    ret

.sr_shrink:
    ; beta = max(1.0, sqrt((h_in * w_in) / max_pixels)) (FIX3: prevent narrow strips like 3200x16 from growing!)
    mov     eax, edi
    mov     r10d, esi
    imul    rax, r10                    ; h_in * w_in
    cvtsi2sd xmm0, rax
    mov     eax, ecx
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    sqrtsd  xmm0, xmm0                  ; beta
    maxsd   xmm0, [rel vis_f64_one]     ; clamp beta >= 1.0
    ; h_bar = max(32, floor(h_in / beta / 32) * 32)
    mov     eax, edi
    cvtsi2sd xmm1, rax
    divsd   xmm1, xmm0
    divsd   xmm1, [rel vis_f64_factor]
    cvttsd2si eax, xmm1
    shl     eax, 5
    cmp     eax, 32
    jae     .sr_sh_ok
    mov     eax, 32
.sr_sh_ok:
    mov     r11d, eax                   ; r11d = h_bar
    mov     eax, esi
    cvtsi2sd xmm1, rax
    divsd   xmm1, xmm0
    divsd   xmm1, [rel vis_f64_factor]
    cvttsd2si eax, xmm1
    shl     eax, 5
    cmp     eax, 32
    jae     .sr_sw_ok
    mov     eax, 32
.sr_sw_ok:
    mov     r10d, eax                   ; r10d = w_bar
    ; Enforce h_bar * w_bar <= max_pixels by capping the larger dim to multiple of 32 (FIX3)
    mov     eax, r11d
    imul    rax, r10                    ; h_bar * w_bar (64-bit)
    mov     edx, ecx                    ; zero-extend max_pixels into rdx
    cmp     rax, rdx
    jbe     .sr_sh_done
    cmp     r11d, r10d
    jae     .sr_cap_h
    ; w_bar > h_bar: w_bar = max(32, floor((max_pixels / h_bar) / 32) * 32)
    mov     eax, ecx
    xor     edx, edx
    div     r11d
    and     eax, ~31
    cmp     eax, 32
    jae     .sr_cap_w_ok
    mov     eax, 32
.sr_cap_w_ok:
    mov     r10d, eax
    jmp     .sr_sh_done
.sr_cap_h:
    ; h_bar >= w_bar: h_bar = max(32, floor((max_pixels / w_bar) / 32) * 32)
    mov     eax, ecx
    xor     edx, edx
    div     r10d
    and     eax, ~31
    cmp     eax, 32
    jae     .sr_cap_h_ok
    mov     eax, 32
.sr_cap_h_ok:
    mov     r11d, eax
.sr_sh_done:
    mov     [r8], r11d
    mov     [r9], r10d
    xor     eax, eax
    ret

.sr_grow:
    ; Bound upscaling by 4x linear factor (16x area) so 1x1 never explodes (transformers #51350)!
    mov     eax, edi
    mov     r10d, esi
    imul    rax, r10                    ; src_area
    cvtsi2sd xmm1, rax
    mov     eax, edx
    cvtsi2sd xmm0, rax                  ; min_pixels
    divsd   xmm0, xmm1
    sqrtsd  xmm0, xmm0                  ; beta = sqrt(min_pixels / src_area)
    minsd   xmm0, [rel vis_f64_max_upscale]
    ; h_bar = max(32, ceil(h_in * beta / 32) * 32)
    mov     eax, edi
    cvtsi2sd xmm1, rax
    mulsd   xmm1, xmm0
    divsd   xmm1, [rel vis_f64_factor]
    cvttsd2si eax, xmm1
    cvtsi2sd xmm2, eax
    ucomisd xmm1, xmm2
    jbe     .sr_gh_noc
    inc     eax
.sr_gh_noc:
    shl     eax, 5
    cmp     eax, 32
    jae     .sr_gh_ok
    mov     eax, 32
.sr_gh_ok:
    mov     [r8], eax
    mov     eax, esi
    cvtsi2sd xmm1, rax
    mulsd   xmm1, xmm0
    divsd   xmm1, [rel vis_f64_factor]
    cvttsd2si eax, xmm1
    cvtsi2sd xmm2, eax
    ucomisd xmm1, xmm2
    jbe     .sr_gw_noc
    inc     eax
.sr_gw_noc:
    shl     eax, 5
    cmp     eax, 32
    jae     .sr_gw_ok
    mov     eax, 32
.sr_gw_ok:
    mov     [r9], eax
    xor     eax, eax
    ret

.sr_einval:
    mov     eax, VIS_ERR_INVALID
    ret

; int vis_build_cu_seqlens(
;     rdi = const uint32_t *img_patches,
;     esi = uint32_t n_imgs,
;     edx = uint32_t max_imgs (>= n_imgs; trailing slots repeat-last padded per vllm #65453!),
;     rcx = uint32_t *out_cu_seqlens (length max_imgs + 1),
;     r8  = uint32_t *out_cta_map    (optional, NULL allowed),
;     r9  = uint32_t *out_total_ctas (optional, NULL allowed)
; ) -> eax = VIS_OK or error
vis_build_cu_seqlens:
    test    rcx, rcx
    jz      .cu_einval
    cmp     edx, esi
    jb      .cu_einval
    cmp     esi, 65535
    ja      .cu_ebounds_np
    test    esi, esi
    jz      .cu_in_ok
    test    rdi, rdi
    jz      .cu_einval
.cu_in_ok:

    mov     dword [rcx], 0
    xor     eax, eax                    ; cum_sum
    xor     r10d, r10d                  ; total_ctas
    xor     r11d, r11d                  ; img_id = 0..n_imgs-1
.cu_lp:
    cmp     r11d, esi
    jae     .cu_pad
    mov     eax, [rcx + r11*4]
    push    rdx
    mov     edx, [rdi + r11*4]          ; patches for img
    add     eax, edx
    jc      .cu_pop_ebounds
    cmp     eax, VIS_MAX_VIT_PATCHES
    ja      .cu_pop_plim
    mov     [rcx + r11*4 + 4], eax
    ; Emit cta_map entries for Br=64 if out_cta_map != NULL
    test    r8, r8
    jz      .cu_next_img
    test    edx, edx
    jz      .cu_next_img
    add     edx, 63
    shr     edx, 6                      ; n_q_blks = ceil(patches / 64)
    push    rbx
    xor     ebx, ebx                    ; q_blk = 0..n_q_blks-1
.cu_map_lp:
    cmp     ebx, edx
    jae     .cu_map_done
    mov     eax, ebx
    shl     eax, 16
    or      eax, r11d                   ; (img_id | (q_blk << 16))
    mov     [r8 + r10*4], eax
    inc     r10d
    inc     ebx
    jmp     .cu_map_lp
.cu_map_done:
    pop     rbx
.cu_next_img:
    pop     rdx
    inc     r11d
    jmp     .cu_lp

.cu_pad:
    ; Repeat-last padding for cu_seqlens[n_imgs+1 .. max_imgs] (vllm #65453)!
    mov     eax, [rcx + rsi*4]
.cu_pad_lp:
    cmp     r11d, edx
    jae     .cu_done
    mov     [rcx + r11*4 + 4], eax
    inc     r11d
    jmp     .cu_pad_lp

.cu_done:
    test    r9, r9
    jz      .cu_ok
    mov     [r9], r10d
.cu_ok:
    xor     eax, eax
    ret
.cu_pop_ebounds:
    pop     rdx
.cu_ebounds_np:
    mov     eax, VIS_ERR_BOUNDS
    ret
.cu_pop_plim:
    pop     rdx
    mov     eax, VIS_ERR_PATCH_LIMIT
    ret
.cu_einval:
    mov     eax, VIS_ERR_INVALID
    ret

; int vis_plan_mrope_3d(
;     rdi = const uint32_t *tokens,
;     esi = uint32_t n_tokens,
;     rdx = const VisGridTHW *img_grids  (NULL allowed when n_imgs == 0),
;     ecx = uint32_t n_imgs,
;     r8d = uint32_t cached_prefix_len,
;     r9d = int32_t  prev_rope_delta,
;     [rsp+8]  = uint32_t *out_thw       ([n_tokens, 3] u32 triples),
;     [rsp+16] = int32_t  *out_rope_delta
; ) -> eax = VIS_OK or error
vis_plan_mrope_3d:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Saved 6 regs = 48 bytes; arg7 at [rsp+56], arg8 at [rsp+64]
    mov     r14, [rsp + 56]             ; out_thw
    mov     r15, [rsp + 64]             ; out_rope_delta
    test    r15, r15
    jz      .mr3_einval
    ; Validate cur_pos = (int64_t)cached_prefix_len + (int64_t)prev_rope_delta in [0, 0x7fffffff]
    mov     eax, r8d                    ; zero-extended u32
    movsxd  r10, r9d
    add     rax, r10
    js      .mr3_einval                 ; negative start position invalid
    cmp     rax, 0x7fffffff
    ja      .mr3_einval
    mov     rbx, rax                    ; rbx = cur_pos
    test    esi, esi
    jz      .mr3_empty
    test    rdi, rdi
    jz      .mr3_einval
    test    r14, r14
    jz      .mr3_einval
    test    ecx, ecx
    jz      .mr3_grids_ok
    test    rdx, rdx
    jz      .mr3_einval
.mr3_grids_ok:
    mov     r12, rdi                    ; tokens
    mov     r13d, esi                   ; n_tokens
    mov     rbp, rdx                    ; img_grids
    xor     r10d, r10d                  ; tok_i = 0
    xor     r11d, r11d                  ; img_i = 0
    push    r8                          ; save cached_prefix_len
    push    rcx                         ; save n_imgs

.mr3_tok_lp:
    cmp     r10d, r13d
    jae     .mr3_done_scan
    mov     eax, [r12 + r10*4]
    cmp     eax, VIS_TOK_IMAGE_PAD
    je      .mr3_img_span
    cmp     eax, VIS_TOK_VIDEO_PAD
    je      .mr3_img_span

    ; Text / vision_start / vision_end token: (cur_pos, cur_pos, cur_pos)
    mov     rax, r10
    imul    rax, rax, 12
    mov     [r14 + rax + 0], ebx
    mov     [r14 + rax + 4], ebx
    mov     [r14 + rax + 8], ebx
    inc     rbx
    inc     r10d
    jmp     .mr3_tok_lp

.mr3_img_span:
    ; eax holds exact opening pad token ID (VIS_TOK_IMAGE_PAD or VIS_TOK_VIDEO_PAD)!
    mov     edi, eax                    ; save expected span pad token ID
    ; Must have a corresponding VisGridTHW entry!
    mov     ecx, [rsp]                  ; n_imgs
    cmp     r11d, ecx
    jae     .mr3_pop_mismatch
    mov     eax, r11d
    imul    rax, rax, VGT_SIZE
    mov     r8d, [rbp + rax + VGT_T]    ; T_m
    mov     r9d, [rbp + rax + VGT_H]    ; H_m
    mov     ecx, [rbp + rax + VGT_W]    ; W_m
    test    r8d, r8d
    jz      .mr3_pop_einval
    test    r9d, r9d
    jz      .mr3_pop_einval
    test    ecx, ecx
    jz      .mr3_pop_einval
    inc     r11d

    ; Overflow-safe 64-bit unsigned check: T_m * H_m * W_m <= n_tokens - tok_i!
    mov     eax, r8d
    mul     r9                          ; rdx:rax = T_m * H_m
    test    rdx, rdx
    jnz     .mr3_pop_mismatch
    mul     rcx                         ; rdx:rax = T_m * H_m * W_m
    test    rdx, rdx
    jnz     .mr3_pop_mismatch
    mov     rdx, r10
    add     rdx, rax
    jc      .mr3_pop_mismatch
    cmp     rdx, r13
    ja      .mr3_pop_mismatch

    ; Emit (cur_pos+t, cur_pos+h, cur_pos+w) requiring exact consistent pad token ID!
    push    rdi                         ; [rsp+32] = expected pad token ID
    push    r11                         ; [rsp+24] = img_i
    push    r8                          ; [rsp+16] = T_m
    push    r9                          ; [rsp+8]  = H_m
    push    rcx                         ; [rsp+0]  = W_m
    xor     edi, edi                    ; t = 0..T_m-1
.mr3_t_lp:
    cmp     edi, [rsp + 16]
    jae     .mr3_span_done
    xor     esi, esi                    ; h = 0..H_m-1
.mr3_h_lp:
    cmp     esi, [rsp + 8]
    jae     .mr3_t_next
    xor     edx, edx                    ; w = 0..W_m-1
.mr3_w_lp:
    cmp     edx, [rsp + 0]
    jae     .mr3_h_next
    mov     eax, [r12 + r10*4]
    cmp     eax, [rsp + 32]
    jne     .mr3_span_mismatch
    mov     rax, r10
    imul    rax, rax, 12
    lea     ecx, [rbx + rdi]
    mov     [r14 + rax + 0], ecx        ; T = cur_pos + t
    lea     ecx, [rbx + rsi]
    mov     [r14 + rax + 4], ecx        ; H = cur_pos + h
    lea     ecx, [rbx + rdx]
    mov     [r14 + rax + 8], ecx        ; W = cur_pos + w
    inc     r10d
    inc     edx
    jmp     .mr3_w_lp
.mr3_h_next:
    inc     esi
    jmp     .mr3_h_lp
.mr3_t_next:
    inc     edi
    jmp     .mr3_t_lp

.mr3_span_mismatch:
    add     rsp, 40
    jmp     .mr3_pop_mismatch

.mr3_span_done:
    ; Advance cur_pos += max(T_m, H_m, W_m) (transformers #51634 exact!)
    pop     rcx                         ; W_m
    pop     r9                          ; H_m
    pop     r8                          ; T_m
    pop     r11
    add     rsp, 8                      ; discard expected pad token ID
    mov     eax, r8d
    cmp     eax, r9d
    cmovb   eax, r9d
    cmp     eax, ecx
    cmovb   eax, ecx
    add     rbx, rax
    jmp     .mr3_tok_lp

.mr3_done_scan:
    pop     rcx                         ; n_imgs
    pop     r8                          ; cached_prefix_len
    cmp     r11d, ecx
    jne     .mr3_mismatch
    ; rope_delta = cur_pos - (cached_prefix_len + n_tokens)
    mov     eax, r8d
    add     rax, r13
    sub     rbx, rax
    mov     [r15], ebx
    xor     eax, eax
    jmp     .mr3_ret

.mr3_empty:
    test    ecx, ecx
    jnz     .mr3_mismatch
    mov     [r15], r9d                  ; unchanged delta
    xor     eax, eax
    jmp     .mr3_ret
.mr3_pop_mismatch:
    add     rsp, 16
.mr3_mismatch:
    mov     eax, VIS_ERR_MISMATCH
    jmp     .mr3_ret
.mr3_pop_einval:
    add     rsp, 16
.mr3_einval:
    mov     eax, VIS_ERR_INVALID
.mr3_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 7. Binary PPM (P6) & Raw RGB24 Loader (Adversarial Header/Bomb Hardened)
; ============================================================================

; Internal: _vis_ppm_skip_ws_comments(rdi=cur, rsi=end) -> rax=new_cur or 0 on unterminated comment
_vis_ppm_skip_ws_comments:
    mov     rax, rdi
.pwc_lp:
    cmp     rax, rsi
    jae     .pwc_done
    movzx   ecx, byte [rax]
    cmp     cl, '#'
    je      .pwc_comment
    cmp     cl, ' '
    je      .pwc_inc
    cmp     cl, 9
    je      .pwc_inc
    cmp     cl, 10
    je      .pwc_inc
    cmp     cl, 13
    je      .pwc_inc
    ret
.pwc_inc:
    inc     rax
    jmp     .pwc_lp
.pwc_comment:
    inc     rax
.pwc_c_lp:
    cmp     rax, rsi
    jae     .pwc_fail                   ; unterminated comment at EOF -> malformed!
    cmp     byte [rax], 10
    je      .pwc_c_end
    inc     rax
    jmp     .pwc_c_lp
.pwc_c_end:
    inc     rax
    jmp     .pwc_lp
.pwc_done:
    ret
.pwc_fail:
    xor     eax, eax
    ret

; Internal: _vis_ppm_read_u32(rdi=cur, rsi=end, rdx=&val) -> rax=next_cur or 0
_vis_ppm_read_u32:
    call    _vis_ppm_skip_ws_comments
    test    rax, rax
    jz      .pru_fail
    cmp     rax, rsi
    jae     .pru_fail
    xor     r8, r8
    xor     r9d, r9d
.pru_lp:
    cmp     rax, rsi
    jae     .pru_done
    movzx   ecx, byte [rax]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .pru_done
    imul    r8, r8, 10
    movzx   rcx, cl
    add     r8, rcx
    mov     r10d, 0xffffffff
    cmp     r8, r10
    ja      .pru_fail                   ; u32 overflow guard!
    inc     r9d
    inc     rax
    jmp     .pru_lp
.pru_done:
    test    r9d, r9d
    jz      .pru_fail
    mov     [rdx], r8d
    ret
.pru_fail:
    xor     eax, eax
    ret

; int vis_parse_ppm_p6(
;     rdi = const uint8_t *buf,
;     rsi = uint64_t len,
;     edx = uint32_t max_pixels (0 -> VIS_MAX_RAW_PIXELS),
;     rcx = VisImageView *out
; ) -> eax = VIS_OK or error
vis_parse_ppm_p6:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; [rsp+0]=w, [rsp+4]=h, [rsp+8]=maxval
    test    rdi, rdi
    jz      .ppm_einval
    test    rcx, rcx
    jz      .ppm_einval
    cmp     rsi, 11                     ; minimum valid P6 "P6\n1 1\n255\nRGB" = 14 B
    jb      .ppm_eformat
    mov     rbx, rcx
    mov     r12, rdi                    ; cur
    lea     r13, [rdi + rsi]            ; end
    test    edx, edx
    jnz     .ppm_has_mp
    mov     edx, VIS_MAX_RAW_PIXELS
.ppm_has_mp:
    mov     [rsp + 12], edx             ; max_pixels

    ; Magic "P6" followed by whitespace or '#'
    cmp     byte [r12 + 0], 'P'
    jne     .ppm_eformat
    cmp     byte [r12 + 1], '6'
    jne     .ppm_eformat
    movzx   eax, byte [r12 + 2]
    cmp     al, ' '
    je      .ppm_m_ok
    cmp     al, 9
    je      .ppm_m_ok
    cmp     al, 10
    je      .ppm_m_ok
    cmp     al, 13
    je      .ppm_m_ok
    cmp     al, '#'
    jne     .ppm_eformat
.ppm_m_ok:
    add     r12, 2

    ; Read width, height, maxval
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rsp + 0]
    call    _vis_ppm_read_u32
    test    rax, rax
    jz      .ppm_eformat
    mov     rdi, rax
    mov     rsi, r13
    lea     rdx, [rsp + 4]
    call    _vis_ppm_read_u32
    test    rax, rax
    jz      .ppm_eformat
    mov     rdi, rax
    mov     rsi, r13
    lea     rdx, [rsp + 8]
    call    _vis_ppm_read_u32
    test    rax, rax
    jz      .ppm_eformat
    mov     r12, rax

    ; Strictly require ONE single whitespace byte after maxval (binary pixels may start with 0x0a/0x20!)
    cmp     r12, r13
    jae     .ppm_eformat
    movzx   eax, byte [r12]
    cmp     al, ' '
    je      .ppm_sep_ok
    cmp     al, 9
    je      .ppm_sep_ok
    cmp     al, 10
    je      .ppm_sep_ok
    cmp     al, 13
    jne     .ppm_eformat
.ppm_sep_ok:
    inc     r12                         ; pixel_ptr

    ; Validate width > 0, height > 0, maxval == 255, w*h <= max_pixels
    mov     eax, [rsp + 0]              ; width
    mov     ecx, [rsp + 4]              ; height
    test    eax, eax
    jz      .ppm_eformat
    test    ecx, ecx
    jz      .ppm_eformat
    cmp     eax, 0x55555555             ; guard u32 stride = width * 3 against wrap!
    ja      .ppm_ebounds
    cmp     dword [rsp + 8], 255
    jne     .ppm_eformat

    mov     r8, rax
    imul    r8, rcx                     ; u64 total_pixels (cannot overflow u32*u32)
    mov     edx, [rsp + 12]
    cmp     r8, rdx
    ja      .ppm_ebounds
    imul    r9, r8, 3                   ; exact RGB24 byte count
    mov     rdx, r13
    sub     rdx, r12                    ; remaining payload bytes
    cmp     rdx, r9
    jb      .ppm_ebounds                ; truncated pixel payload!

    mov     [rbx + VIV_PTR], r12
    mov     [rbx + VIV_N_BYTES], r9
    mov     [rbx + VIV_WIDTH], eax
    mov     [rbx + VIV_HEIGHT], ecx
    imul    eax, eax, 3
    mov     [rbx + VIV_STRIDE], eax
    xor     eax, eax
    jmp     .ppm_ret

.ppm_ebounds:
    mov     eax, VIS_ERR_BOUNDS
    jmp     .ppm_ret
.ppm_eformat:
    mov     eax, VIS_ERR_FORMAT
    jmp     .ppm_ret
.ppm_einval:
    mov     eax, VIS_ERR_INVALID
.ppm_ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; int vis_ingest_rgb24(
;     rdi = const uint8_t *rgb24,
;     rsi = uint64_t len,
;     edx = uint32_t width,
;     ecx = uint32_t height,
;     r8d = uint32_t max_pixels (0 -> VIS_MAX_RAW_PIXELS),
;     r9  = VisImageView *out
; ) -> eax = VIS_OK or error
vis_ingest_rgb24:
    test    rdi, rdi
    jz      .ir_einval
    test    r9, r9
    jz      .ir_einval
    test    edx, edx
    jz      .ir_einval
    test    ecx, ecx
    jz      .ir_einval
    cmp     edx, 0x55555555             ; guard u32 stride = width * 3 against wrap!
    ja      .ir_ebounds
    test    r8d, r8d
    jnz     .ir_has_mp
    mov     r8d, VIS_MAX_RAW_PIXELS
.ir_has_mp:
    mov     eax, edx
    imul    rax, rcx
    cmp     rax, r8
    ja      .ir_ebounds
    imul    rax, rax, 3
    cmp     rsi, rax
    jb      .ir_ebounds
    mov     [r9 + VIV_PTR], rdi
    mov     [r9 + VIV_N_BYTES], rax
    mov     [r9 + VIV_WIDTH], edx
    mov     [r9 + VIV_HEIGHT], ecx
    imul    edx, edx, 3
    mov     [r9 + VIV_STRIDE], edx
    xor     eax, eax
    ret
.ir_ebounds:
    mov     eax, VIS_ERR_BOUNDS
    ret
.ir_einval:
    mov     eax, VIS_ERR_INVALID
    ret

; ============================================================================
; 8. Pure x86-64 FIPS 180-4 SHA-256 (Zero Libc, Zero Extensions Required)
; ============================================================================

; Internal: _vis_sha256_compress(rdi = uint32_t state[8], rsi = const uint8_t block[64])
_vis_sha256_compress:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; W[64] = 256 bytes at [rsp+0], state ptr at [rsp+256]
    sub     rsp, 264
    mov     [rsp + 256], rdi

    ; Load W[0..15] big-endian
    xor     ecx, ecx
.shc_ld:
    mov     eax, [rsi + rcx*4]
    bswap   eax
    mov     [rsp + rcx*4], eax
    inc     ecx
    cmp     ecx, 16
    jb      .shc_ld

    ; Expand W[16..63]
.shc_exp:
    ; s0 = ror(w[i-15], 7) ^ ror(w[i-15], 18) ^ (w[i-15] >> 3)
    mov     eax, [rsp + rcx*4 - 60]
    mov     edx, eax
    mov     r8d, eax
    ror     eax, 7
    ror     edx, 18
    shr     r8d, 3
    xor     eax, edx
    xor     eax, r8d
    ; s1 = ror(w[i-2], 17) ^ ror(w[i-2], 19) ^ (w[i-2] >> 10)
    mov     edx, [rsp + rcx*4 - 8]
    mov     r8d, edx
    mov     r9d, edx
    ror     edx, 17
    ror     r8d, 19
    shr     r9d, 10
    xor     edx, r8d
    xor     edx, r9d
    add     eax, [rsp + rcx*4 - 64]     ; + w[i-16]
    add     eax, [rsp + rcx*4 - 28]     ; + w[i-7]
    add     eax, edx                    ; + s1
    mov     [rsp + rcx*4], eax
    inc     ecx
    cmp     ecx, 64
    jb      .shc_exp

    ; Load working vars a..h into registers:
    ; a=r8d, b=r9d, c=r10d, d=r11d, e=r12d, f=r13d, g=r14d, h=r15d
    mov     rdi, [rsp + 256]
    mov     r8d,  [rdi + 0]
    mov     r9d,  [rdi + 4]
    mov     r10d, [rdi + 8]
    mov     r11d, [rdi + 12]
    mov     r12d, [rdi + 16]
    mov     r13d, [rdi + 20]
    mov     r14d, [rdi + 24]
    mov     r15d, [rdi + 28]

    lea     rsi, [rel vis_sha256_k]
    xor     ecx, ecx
.shc_rnd:
    ; S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)
    mov     eax, r12d
    mov     edx, r12d
    mov     ebx, r12d
    ror     eax, 6
    ror     edx, 11
    ror     ebx, 25
    xor     eax, edx
    xor     eax, ebx
    ; ch = (e & f) ^ (~e & g)
    mov     edx, r12d
    and     edx, r13d
    mov     ebx, r12d
    not     ebx
    and     ebx, r14d
    xor     edx, ebx
    ; temp1 = h + S1 + ch + K[i] + W[i] -> ebp
    mov     ebp, r15d
    add     ebp, eax
    add     ebp, edx
    add     ebp, [rsi + rcx*4]
    add     ebp, [rsp + rcx*4]

    ; S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)
    mov     eax, r8d
    mov     edx, r8d
    mov     ebx, r8d
    ror     eax, 2
    ror     edx, 13
    ror     ebx, 22
    xor     eax, edx
    xor     eax, ebx
    ; maj = (a & b) ^ (a & c) ^ (b & c)
    mov     edx, r8d
    and     edx, r9d
    mov     ebx, r8d
    and     ebx, r10d
    xor     edx, ebx
    mov     ebx, r9d
    and     ebx, r10d
    xor     edx, ebx
    add     eax, edx                    ; temp2 = S0 + maj

    ; Rotate state: h=g, g=f, f=e, e=d+temp1, d=c, c=b, b=a, a=temp1+temp2
    mov     r15d, r14d
    mov     r14d, r13d
    mov     r13d, r12d
    lea     r12d, [r11d + ebp]
    mov     r11d, r10d
    mov     r10d, r9d
    mov     r9d,  r8d
    lea     r8d,  [ebp + eax]

    inc     ecx
    cmp     ecx, 64
    jb      .shc_rnd

    mov     rdi, [rsp + 256]
    add     [rdi + 0],  r8d
    add     [rdi + 4],  r9d
    add     [rdi + 8],  r10d
    add     [rdi + 12], r11d
    add     [rdi + 16], r12d
    add     [rdi + 20], r13d
    add     [rdi + 24], r14d
    add     [rdi + 28], r15d

    add     rsp, 264
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void vis_sha256(rdi = const uint8_t *data, rsi = uint64_t len, rdx = uint8_t out_digest[32])
vis_sha256:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; [rsp+0..31]  = u32 state[8]
    ; [rsp+32..95] = u8  pad_blk[64]
    sub     rsp, 112
    mov     r12, rdi                    ; data
    mov     r13, rsi                    ; total_len
    mov     r14, rdx                    ; out_digest

    ; Init state from FIPS 180-4 IV
    lea     rsi, [rel vis_sha256_iv]
    mov     rdi, rsp
    mov     edx, 32
    call    _vis_memcpy

    ; Process full 64-byte blocks directly from data
    mov     rbx, r13                    ; rem
.sh_blk_lp:
    cmp     rbx, 64
    jb      .sh_tail
    mov     rdi, rsp
    mov     rsi, r12
    call    _vis_sha256_compress
    add     r12, 64
    sub     rbx, 64
    jmp     .sh_blk_lp

.sh_tail:
    ; Zero pad_blk[64], copy remaining rbx bytes, append 0x80
    lea     rdi, [rsp + 32]
    mov     esi, 64
    call    _vis_memset_zero
    test    rbx, rbx
    jz      .sh_no_rem
    lea     rdi, [rsp + 32]
    mov     rsi, r12
    mov     rdx, rbx
    call    _vis_memcpy
.sh_no_rem:
    mov     byte [rsp + 32 + rbx], 0x80
    cmp     rbx, 56
    jb      .sh_write_len

    ; Need two padding blocks
    mov     rdi, rsp
    lea     rsi, [rsp + 32]
    call    _vis_sha256_compress
    lea     rdi, [rsp + 32]
    mov     esi, 64
    call    _vis_memset_zero

.sh_write_len:
    mov     rax, r13
    shl     rax, 3                      ; bit length
    bswap   rax
    mov     [rsp + 32 + 56], rax
    mov     rdi, rsp
    lea     rsi, [rsp + 32]
    call    _vis_sha256_compress

    ; Write big-endian 32-byte digest
    xor     ecx, ecx
.sh_out_lp:
    mov     eax, [rsp + rcx*4]
    bswap   eax
    mov     [r14 + rcx*4], eax
    inc     ecx
    cmp     ecx, 8
    jb      .sh_out_lp

    add     rsp, 112
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 9. 121 GiB DDR4 SHA-256 Visual Embedding Ring Cache (mm_hash)
; ============================================================================

; int vis_cache_init(rdi = VisEmbedCache *c, rsi = uint64_t cap_bytes, edx = uint32_t max_entries)
vis_cache_init:
    push    rbx
    push    r12
    push    r13
    test    rdi, rdi
    jz      .ci_einval
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    test    r12, r12
    jnz     .ci_has_cap
    mov     r12, VIS_DEFAULT_CACHE_BYTES
.ci_has_cap:
    ; Align capacity up to 4096 B
    add     r12, 4095
    jc      .ci_einval
    and     r12, ~4095
    test    r13d, r13d
    jnz     .ci_has_ent
    mov     r13d, VIS_DEFAULT_CACHE_ENTRIES
.ci_has_ent:
    mov     rdi, rbx
    mov     esi, VEC_SIZE
    call    _vis_memset_zero

    ; mmap ring buffer
    xor     edi, edi
    mov     rsi, r12
    mov     edx, VIS_PROT_RW
    mov     r10d, (VIS_MAP_PRIVATE | VIS_MAP_ANONYMOUS)
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .ci_oom
    mov     [rbx + VEC_RING_PTR], rax
    mov     [rbx + VEC_RING_CAP], r12

    ; mmap entry table (max_entries * 64 aligned to 4096)
    mov     eax, r13d
    shl     rax, 6
    add     rax, 4095
    and     rax, ~4095
    push    rax
    xor     edi, edi
    mov     rsi, rax
    mov     edx, VIS_PROT_RW
    mov     r10d, (VIS_MAP_PRIVATE | VIS_MAP_ANONYMOUS)
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    pop     rcx
    cmp     rax, -4095
    jae     .ci_fail_ring
    mov     [rbx + VEC_ENTRIES_PTR], rax
    mov     [rbx + VEC_ENTRIES_MAPPED], rcx
    mov     [rbx + VEC_MAX_ENTRIES], r13d
    xor     eax, eax
    jmp     .ci_ret

.ci_fail_ring:
    mov     rdi, [rbx + VEC_RING_PTR]
    mov     rsi, [rbx + VEC_RING_CAP]
    mov     eax, SYS_munmap
    syscall
    mov     qword [rbx + VEC_RING_PTR], 0
.ci_oom:
    mov     eax, VIS_ERR_OOM
    jmp     .ci_ret
.ci_einval:
    mov     eax, VIS_ERR_INVALID
.ci_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void vis_cache_destroy(rdi = VisEmbedCache *c)
vis_cache_destroy:
    push    rbx
    test    rdi, rdi
    jz      .cd_ret
    mov     rbx, rdi
    mov     rdi, [rbx + VEC_RING_PTR]
    mov     rsi, [rbx + VEC_RING_CAP]
    test    rdi, rdi
    jz      .cd_ent
    mov     eax, SYS_munmap
    syscall
.cd_ent:
    mov     rdi, [rbx + VEC_ENTRIES_PTR]
    mov     rsi, [rbx + VEC_ENTRIES_MAPPED]
    test    rdi, rdi
    jz      .cd_zero
    mov     eax, SYS_munmap
    syscall
.cd_zero:
    mov     rdi, rbx
    mov     esi, VEC_SIZE
    call    _vis_memset_zero
.cd_ret:
    pop     rbx
    ret

; Internal: _vis_hash_eq32(rdi=a, rsi=b) -> eax=1 if equal else 0
_vis_hash_eq32:
    mov     rax, [rdi + 0]
    xor     rax, [rsi + 0]
    mov     rdx, [rdi + 8]
    xor     rdx, [rsi + 8]
    or      rax, rdx
    mov     rdx, [rdi + 16]
    xor     rdx, [rsi + 16]
    or      rax, rdx
    mov     rdx, [rdi + 24]
    xor     rdx, [rsi + 24]
    or      rax, rdx
    sete    al
    movzx   eax, al
    ret

; int vis_cache_put(
;     rdi = VisEmbedCache *c,
;     rsi = const uint8_t sha256[32],
;     edx = uint32_t target_w,
;     ecx = uint32_t target_h,
;     r8d = uint32_t n_merged_tokens,
;     r9  = const void *embeds,
;     [rsp+8] = uint64_t embed_bytes
; ) -> eax = VIS_OK or error
vis_cache_put:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Saved 6 regs = 48 bytes; arg7 at [rsp+56]
    mov     r15, [rsp + 56]             ; embed_bytes
    test    rdi, rdi
    jz      .cp2_einval
    test    rsi, rsi
    jz      .cp2_einval
    test    r9, r9
    jz      .cp2_einval
    test    r15, r15
    jz      .cp2_einval
    mov     rbx, rdi
    cmp     qword [rbx + VEC_RING_PTR], 0
    je      .cp2_einval
    cmp     qword [rbx + VEC_RING_CAP], 0
    je      .cp2_einval
    cmp     qword [rbx + VEC_ENTRIES_PTR], 0
    je      .cp2_einval
    cmp     dword [rbx + VEC_MAX_ENTRIES], 0
    je      .cp2_einval
    ; Align embed_bytes up to 64 B for ring placement
    mov     r14, r15
    add     r14, 63
    jc      .cp2_ebounds
    and     r14, ~63
    cmp     r14, [rbx + VEC_RING_CAP]
    ja      .cp2_ebounds

    mov     r12, rsi                    ; sha256 ptr
    mov     r13, r9                     ; embeds ptr
    push    rdx                         ; [rsp+16] = target_w
    push    rcx                         ; [rsp+8]  = target_h
    push    r8                          ; [rsp+0]  = n_merged

    ; Compute write offset (wrap to 0 if write_head + aligned_len > cap)
    mov     rbp, [rbx + VEC_WRITE_HEAD]
    mov     rax, rbp
    add     rax, r14
    cmp     rax, [rbx + VEC_RING_CAP]
    jbe     .cp2_off_ok
    xor     ebp, ebp                    ; wrap around to 0!
.cp2_off_ok:
    ; New span is [rbp, rbp + r14). Evict any live entry that:
    ;   (a) matches same (sha256, target_w, target_h), OR
    ;   (b) overlaps [rbp, rbp + r14) in ring!
    mov     r10, [rbx + VEC_ENTRIES_PTR]
    mov     r11d, [rbx + VEC_MAX_ENTRIES]
    xor     r8d, r8d                    ; idx
.cp2_ev_lp:
    cmp     r8d, r11d
    jae     .cp2_ev_done
    mov     rax, r8
    shl     rax, 6
    lea     r9, [r10 + rax]             ; entry ptr
    cmp     dword [r9 + VCE_VALID], 0
    je      .cp2_ev_next

    ; Check ring overlap: !(entry_end <= rbp || entry_start >= rbp + r14)
    mov     rax, [r9 + VCE_RING_OFF]
    mov     rcx, [r9 + VCE_BYTE_LEN]
    add     rcx, 63
    and     rcx, ~63
    add     rcx, rax                    ; entry_end
    cmp     rcx, rbp
    jbe     .cp2_chk_dup
    lea     rdx, [rbp + r14]            ; new_end
    cmp     rax, rdx
    jae     .cp2_chk_dup
    jmp     .cp2_do_evict

.cp2_chk_dup:
    mov     eax, [rsp + 16]             ; target_w
    cmp     [r9 + VCE_TARGET_W], eax
    jne     .cp2_ev_next
    mov     eax, [rsp + 8]              ; target_h
    cmp     [r9 + VCE_TARGET_H], eax
    jne     .cp2_ev_next
    mov     rdi, r9
    mov     rsi, r12
    call    _vis_hash_eq32
    test    eax, eax
    jz      .cp2_ev_next

.cp2_do_evict:
    mov     dword [r9 + VCE_VALID], 0
    dec     dword [rbx + VEC_LIVE_ENTRIES]
    mov     rax, [r9 + VCE_BYTE_LEN]
    sub     [rbx + VEC_LIVE_BYTES], rax
    inc     qword [rbx + VEC_EVICTIONS]

.cp2_ev_next:
    inc     r8d
    jmp     .cp2_ev_lp

.cp2_ev_done:
    ; Pick entry slot (prefer first free slot starting at next_entry_slot; else evict next_entry_slot)
    mov     r8d, [rbx + VEC_NEXT_SLOT]
    xor     ecx, ecx                    ; scan count
    mov     r11d, [rbx + VEC_MAX_ENTRIES]
.cp2_slot_lp:
    cmp     ecx, r11d
    jae     .cp2_force_slot
    mov     eax, r8d
    shl     rax, 6
    lea     r9, [r10 + rax]
    cmp     dword [r9 + VCE_VALID], 0
    je      .cp2_got_slot
    inc     r8d
    cmp     r8d, r11d
    jb      .cp2_sn_nw
    xor     r8d, r8d
.cp2_sn_nw:
    inc     ecx
    jmp     .cp2_slot_lp

.cp2_force_slot:
    mov     r8d, [rbx + VEC_NEXT_SLOT]
    mov     eax, r8d
    shl     rax, 6
    lea     r9, [r10 + rax]
    cmp     dword [r9 + VCE_VALID], 0
    je      .cp2_got_slot
    mov     dword [r9 + VCE_VALID], 0
    dec     dword [rbx + VEC_LIVE_ENTRIES]
    mov     rax, [r9 + VCE_BYTE_LEN]
    sub     [rbx + VEC_LIVE_BYTES], rax
    inc     qword [rbx + VEC_EVICTIONS]

.cp2_got_slot:
    ; Advance next_entry_slot = (r8d + 1) % max_entries
    lea     eax, [r8d + 1]
    cmp     eax, r11d
    jb      .cp2_ns_ok
    xor     eax, eax
.cp2_ns_ok:
    mov     [rbx + VEC_NEXT_SLOT], eax

    ; Copy payload into ring[rbp .. rbp+r15]
    push    r9
    mov     rdi, [rbx + VEC_RING_PTR]
    add     rdi, rbp
    mov     rsi, r13
    mov     rdx, r15
    call    _vis_memcpy
    pop     r9

    ; Populate entry metadata
    mov     rdi, r9
    mov     rsi, r12
    mov     edx, 32
    push    r9
    call    _vis_memcpy
    pop     r9
    pop     r8                          ; n_merged
    pop     rcx                         ; target_h
    pop     rdx                         ; target_w
    mov     [r9 + VCE_TARGET_W], edx
    mov     [r9 + VCE_TARGET_H], ecx
    mov     [r9 + VCE_RING_OFF], rbp
    mov     [r9 + VCE_BYTE_LEN], r15
    mov     [r9 + VCE_N_MERGED], r8d
    mov     dword [r9 + VCE_VALID], 1

    ; Update write_head and live stats
    lea     rax, [rbp + r14]
    cmp     rax, [rbx + VEC_RING_CAP]
    jb      .cp2_wh_ok
    xor     eax, eax
.cp2_wh_ok:
    mov     [rbx + VEC_WRITE_HEAD], rax
    inc     dword [rbx + VEC_LIVE_ENTRIES]
    add     [rbx + VEC_LIVE_BYTES], r15
    xor     eax, eax
    jmp     .cp2_ret

.cp2_ebounds:
    mov     eax, VIS_ERR_BOUNDS
    jmp     .cp2_ret
.cp2_einval:
    mov     eax, VIS_ERR_INVALID
.cp2_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; int vis_cache_get(
;     rdi = VisEmbedCache *c,
;     rsi = const uint8_t sha256[32],
;     edx = uint32_t target_w,
;     ecx = uint32_t target_h,
;     r8  = const void **out_ptr        (optional),
;     r9  = uint32_t *out_n_merged      (optional),
;     [rsp+8] = uint64_t *out_bytes     (optional)
; ) -> eax = 1 on hit, 0 on miss, <0 on invalid args
vis_cache_get:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; Saved 5 regs = 40 bytes; arg7 at [rsp+48]
    mov     r15, [rsp + 48]             ; out_bytes
    test    rdi, rdi
    jz      .cg_einval
    test    rsi, rsi
    jz      .cg_einval
    mov     rbx, rdi
    mov     r10, [rbx + VEC_ENTRIES_PTR]
    test    r10, r10
    jz      .cg_einval
    mov     r11d, [rbx + VEC_MAX_ENTRIES]
    mov     r12, rsi                    ; sha256
    mov     r13d, edx                   ; target_w
    mov     r14d, ecx                   ; target_h
    xor     ecx, ecx
.cg_lp:
    cmp     ecx, r11d
    jae     .cg_miss
    mov     rax, rcx
    shl     rax, 6
    lea     rax, [r10 + rax]
    cmp     dword [rax + VCE_VALID], 0
    je      .cg_next
    cmp     [rax + VCE_TARGET_W], r13d
    jne     .cg_next
    cmp     [rax + VCE_TARGET_H], r14d
    jne     .cg_next
    push    rax
    mov     rdi, rax
    mov     rsi, r12
    call    _vis_hash_eq32
    mov     edx, eax
    pop     rax
    test    edx, edx
    jnz     .cg_hit
.cg_next:
    inc     ecx
    jmp     .cg_lp

.cg_hit:
    inc     qword [rbx + VEC_HITS]
    test    r8, r8
    jz      .cg_no_ptr
    mov     rdx, [rbx + VEC_RING_PTR]
    add     rdx, [rax + VCE_RING_OFF]
    mov     [r8], rdx
.cg_no_ptr:
    test    r9, r9
    jz      .cg_no_nm
    mov     edx, [rax + VCE_N_MERGED]
    mov     [r9], edx
.cg_no_nm:
    test    r15, r15
    jz      .cg_ret_hit
    mov     rdx, [rax + VCE_BYTE_LEN]
    mov     [r15], rdx
.cg_ret_hit:
    mov     eax, 1
    jmp     .cg_ret

.cg_miss:
    inc     qword [rbx + VEC_MISSES]
    xor     eax, eax
    jmp     .cg_ret
.cg_einval:
    mov     eax, VIS_ERR_INVALID
.cg_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
section .text

%endif ; VISION_RUNTIME_INC
