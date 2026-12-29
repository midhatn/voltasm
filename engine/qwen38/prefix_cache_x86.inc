; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; prefix_cache_x86.inc - PR #4 (Q27a SOTA URC + 256K) Pure x86-64 NASM
;   121 GiB DDR4 Host-RAM Hybrid Prefix Checkpointing & State-Handle Subsystem
;
;   Zero libc. Zero malloc. Zero file descriptors. Raw Linux syscalls:
;     SYS_mmap (9), SYS_munmap (11), SYS_madvise (28), SYS_mbind (237).
;   Full 64-bit byte-offset addressing (supports up to 96 GiB host DDR4 budget
;   and 256K-token prefixes [4096 x 64-tok blocks] without 32-bit overflow).
;
; Key SOTA Capabilities:
;   1. 256K-Token Native Prefix Capacity (`max_blks=4096`, `blk_toks=64`,
;      `max_toks=262144`) + O(1) 64-bit FNV-1a/SplitMix64 hash table with
;      exact token verification (0% false collisions) & backward-shift delete.
;   2. Length-Bitmask (`u64[64]` = 4096 bits) + Sorted Length-Directory
;      Radix/Prefix Lookup (`< 1 us` via descending `bsr` scan in
;      `pfx_lookup_aligned_bmask`, plus zero-waste candidate probing in
;      `pfx_lookup_longest`).
;   3. Internal Single-Pass Prefill Checkpointing (`pfx_plan_prefill_checkpoints`
;      + `pfx_insert_checkpoint_cow`): registers semantic `<|im_end|>` (248046,
;      overridable via PfxConfig.sem_tok from GGUF vocab), prompt-end boundary
;      (`PFX_SLF_PROMPT_END`, exempt from Delta=2048 stride), and periodic
;      `Delta = 2048` internal checkpoints while COW-sharing full parent KV
;      blocks (`0 B` duplicate KV, `0 B` redundant DMA!).
;   4. Multi-Mode Namespace Isolation & M-RoPE Continuity: per-context/slot
;      `u64 namespace_salt` (isolating Loop T / LoopCD / vision image hashes)
;      + persisted `i32 rope_delta` per slot; `PFX_SLF_DMA_INFLIGHT` eviction
;      guard; LFU-LRU eviction resistance (SGLang URC) for hot/semantic/
;      prompt-end anchors; pinned live `Q29` handles are NEVER evicted.
;   5. Broadwell/Xeon Hardware Hygiene: 2 MiB boundary-aligned `MAP_HUGETLB`
;      with graceful fallback to `MAP_ANONYMOUS` + `MADV_HUGEPAGE`, `SYS_mbind`
;      NUMA Node-0 pinning with single-node graceful fallback, and AVX2
;      `vmovntdq` non-temporal streaming copy (`pfx_memcpy_nt`).
;   6. Trajectory Fork / Clone / Restore / Publish / Kill State-Handle API
;      (`pfx_fork_handle`, `pfx_clone_handle`, `pfx_restore_handle`,
;       `pfx_publish_handle`, `pfx_kill_handle`, `pfx_handle_cow_kv_block`).
;
; Calling Convention: Linux x86-64 System V AMD64 ABI (16B stack-aligned).
; ============================================================================
%ifndef PREFIX_CACHE_X86_INC
%define PREFIX_CACHE_X86_INC

; --- Return / Error Codes ---
%define PFX_OK                  0
%define PFX_ERR_INVALID         -1
%define PFX_ERR_OOM             -2
%define PFX_ERR_MMAP            -3
%define PFX_ERR_NOTFOUND        -4
%define PFX_ERR_DMA             -5

%define PFX_INVALID_ID          0xFFFFFFFF
%define PFX_SLOT_FREE           0
%define PFX_SLOT_CACHED         1
%define PFX_SLOT_HANDLE         2

; --- 256K Native Capacity & Hybrid Prefill Checkpoint Defaults ---
%define PFX_DEFAULT_BLK_TOKS    64
%define PFX_DEFAULT_MAX_BLKS    4096
%define PFX_DEFAULT_MAX_TOKS    262144
%define PFX_TOK_IM_END          248046      ; Qwen3.8-27B 248K <|im_end|> (override via sem_tok)
%define PFX_DEFAULT_STRIDE      2048
%define PFX_LEN_BMASK_WORDS     64          ; 64 * 64 = 4096 bits (256K / 64)
%define PFX_LEN_BMASK_BYTES     512
%define PFX_EVICT_LFU_WINDOW    16

; --- Config Flags (PfxConfig.flags) ---
%define PFX_CFGF_HUGETLB        (1 << 0)    ; attempt MAP_HUGETLB even if < 2 MiB
%define PFX_CFGF_NUMA_NODE0     (1 << 1)    ; pin arena to NUMA Node 0 via SYS_mbind
%define PFX_CFGF_NO_NT_COPY     (1 << 2)    ; disable AVX2 vmovntdq streaming copy
%define PFX_CFGF_NO_HUGETLB     (1 << 3)    ; skip MAP_HUGETLB attempt

; --- Allocation Telemetry Flags (PfxCtx.alloc_flags) ---
%define PFX_ALLOC_HUGETLB       (1 << 0)    ; arena mapped via MAP_HUGETLB (2 MiB)
%define PFX_ALLOC_THP           (1 << 1)    ; arena advised via MADV_HUGEPAGE
%define PFX_ALLOC_NUMA_BOUND    (1 << 2)    ; arena bound via SYS_mbind(Node 0)
%define PFX_ALLOC_NT_AVX2       (1 << 3)    ; non-temporal vmovntdq copy enabled

; --- Slot Checkpoint Flags (PfxSlot.flags) ---
%define PFX_SLF_SEMANTIC        (1 << 0)    ; semantic <|im_end|> boundary checkpoint
%define PFX_SLF_PERIODIC        (1 << 1)    ; periodic Delta=2048 internal checkpoint
%define PFX_SLF_ALIGNED         (1 << 2)    ; tok_len % blk_toks == 0
%define PFX_SLF_PROMPT_END      (1 << 3)    ; prompt-end boundary (exempt from Delta=2048 stride)
%define PFX_SLF_DMA_INFLIGHT    (1 << 4)    ; active async CE DMA export/restore (eviction-protected)
%define PFX_SLF_HAS_DF2_RING    (1 << 5)    ; slot DDR4 tail contains valid DFlash2 5-layer KV ring snapshot
%define PFX_SLF_COALESCE        (1 << 6)    ; in-flight prefill coalescing divergence checkpoint

; --- URC KV Cache Modes, Per-Layer 64-Token Block Bytes & Domain Salt ---
%define PFX_KV_MODE_FP16        0
%define PFX_KV_MODE_Q8          1
%define PFX_KV_MODE_FP4_NOPE    2
%define PFX_KV_MODE_K8V4        3
%define PFX_KV_BLK_FP16_L       131072      ; 64 * (1024 K + 1024 V)
%define PFX_KV_BLK_Q8_L         69632       ; 64 * (512 K_q8 + 32 K_sc + 512 V_q8 + 32 V_sc)
%define PFX_KV_BLK_FP4_L        40960       ; 64 * (128+8+192+24 K + 256+32 V)
%define PFX_KV_BLK_K8V4_L       53248       ; 64 * (512 K_q8 + 32 K_sc + 256 V_fp4 + 32 V_sc)
%define PFX_K8V4_SALT_TAG       0x4b3856345f555243  ; "K8V4_URC" namespace domain tag

; --- FNV-1a 64-bit & SplitMix64 Constants ---
%define PFX_FNV_OFFSET          0xcbf29ce484222325
%define PFX_FNV_PRIME           0x00000100000001b3
%define PFX_SM64_GOLD           0x9e3779b97f4a7c15
%define PFX_SM64_M1             0xbf58476d1ce4e5b9
%define PFX_SM64_M2             0x94d049bb133111eb

; --- Linux x86-64 Raw Syscall Constants ---
%ifndef SYS_mmap
%define SYS_mmap                9
%endif
%ifndef SYS_munmap
%define SYS_munmap              11
%endif
%ifndef SYS_madvise
%define SYS_madvise             28
%endif
%ifndef SYS_mbind
%define SYS_mbind               237
%endif
%ifndef PROT_RW
%define PROT_RW                 3
%endif
%ifndef MAP_PRIV_ANON
%define MAP_PRIV_ANON           0x22
%endif
%ifndef MAP_HUGETLB
%define MAP_HUGETLB             0x40000
%endif
%ifndef MADV_HUGEPAGE
%define MADV_HUGEPAGE           14
%endif
%ifndef MPOL_PREFERRED
%define MPOL_PREFERRED          1
%endif
%ifndef MPOL_BIND
%define MPOL_BIND               2
%endif
%define PFX_HUGEPAGE_2M         0x200000

; --- PfxConfig Struct (64 bytes, input to pfx_init) ---
%define PFX_CFG_RAM_BUDGET      0       ; u64 total DDR4 RAM budget (0 -> auto from counts)
%define PFX_CFG_ARENA_PTR       8       ; u64 caller-provided arena (NULL -> SYS_mmap)
%define PFX_CFG_GDN_BYTES       16      ; u64 FP32 GDN state bytes per rank (e.g. 75497472)
%define PFX_CFG_KV_BLK_BYTES    24      ; u32 Q8_0_64 KV block bytes per rank (e.g. 1114112)
%define PFX_CFG_BLK_TOKS        28      ; u32 tokens per KV block (0 -> 64)
%define PFX_CFG_MAX_SLOTS       32      ; u32 max checkpoint + handle slots (0 -> auto)
%define PFX_CFG_MAX_KV_BLKS     36      ; u32 physical COW KV block pool size (0 -> auto)
%define PFX_CFG_MAX_BLKS_SLOT   40      ; u32 max KV blocks per slot (0 -> 4096)
%define PFX_CFG_MAX_TOKS_SLOT   44      ; u32 max prefix tokens verified per slot (0 -> 262144)
%define PFX_CFG_N_RANKS         48      ; u32 TP ranks (1 or 2; 0 -> 2)
%define PFX_CFG_FLAGS           52      ; u32 PFX_CFGF_* bitmask
%define PFX_CFG_STRIDE          56      ; u32 periodic checkpoint stride (0 -> 2048)
%define PFX_CFG_SEM_TOK         60      ; u32 semantic boundary token ID (0 -> 248046)
%define PFX_CFG_SIZE            64

; --- PfxDmaOps Struct (64 bytes, Dual-Port MMA staging callbacks) ---
%define PFX_DMA_SET_ACTIVE      0       ; u64 void (*gpu_set_active)(u32 rank [edi])
%define PFX_DMA_COPY            8       ; u64 void (*gpu_dma_copy)(u64 dst [rdi], u64 src [rsi], u64 len [rdx])
%define PFX_DMA_STAGE0          16      ; u64 Dual-Port MMA staging VA rank 0
%define PFX_DMA_STAGE1          24      ; u64 Dual-Port MMA staging VA rank 1
%define PFX_DMA_STAGE_BYTES     32      ; u64 chunk size per staging buffer (e.g. 4 MiB)
%define PFX_DMA_GDN_GPU0        40      ; u64 GPU 0 VRAM VA of FP32 GDN state
%define PFX_DMA_GDN_GPU1        48      ; u64 GPU 1 VRAM VA of FP32 GDN state
%define PFX_DMA_N_RANKS         56      ; u32 ranks (optional mirror)
%define PFX_DMA_FLAGS           60      ; u32 bit0: 1=direct host DMA (skip staging copy)
%define PFX_DMA_SIZE            64

; --- PfxSlot Struct (112 bytes per slot, 16B-aligned, internal to arena) ---
%define PFX_SL_STATE            0       ; u32 (0=FREE, 1=CACHED, 2=HANDLE)
%define PFX_SL_REFCNT           4       ; u32 pin count (0 for CACHED, >=1 for HANDLE)
%define PFX_SL_LRU_PREV         8       ; u32 doubly-linked LRU prev (PFX_INVALID_ID = none)
%define PFX_SL_LRU_NEXT         12      ; u32 doubly-linked LRU next (PFX_INVALID_ID = none)
%define PFX_SL_HASH             16      ; u64 64-bit FNV-1a + SplitMix64 key (salted)
%define PFX_SL_TOK_LEN          24      ; u32 prefix token count
%define PFX_SL_N_KV_BLKS        28      ; u32 number of attached KV blocks
%define PFX_SL_PARENT           32      ; u32 parent slot/handle ID
%define PFX_SL_NEXT_FREE        36      ; u32 free-list link
%define PFX_SL_LAST_SEQ         40      ; u64 monotonic touch sequence
%define PFX_SL_GDN_OFF0         48      ; u64 arena byte offset to rank 0 GDN state
%define PFX_SL_GDN_OFF1         56      ; u64 arena byte offset to rank 1 GDN state
%define PFX_SL_KV_TBL_OFF       64      ; u64 arena byte offset to u32[max_blks_slot]
%define PFX_SL_TOK_OFF          72      ; u64 arena byte offset to u32[max_toks_slot]
%define PFX_SL_HIT_COUNT        80      ; u32 LFU-LRU hit counter (SGLang URC)
%define PFX_SL_FLAGS            84      ; u32 PFX_SLF_* checkpoint classification
%define PFX_SL_NS_SALT          88      ; u64 namespace salt (Loop T / LoopCD / vision hash)
%define PFX_SL_ROPE_DELTA       96      ; i32 M-RoPE position delta persisted with slot
%define PFX_SL_PAD0             100     ; u32 padding
%define PFX_SL_RESERVED0        104     ; u64 reserved (pad to 112 B)
%define PFX_SL_SIZE             112

; --- PfxHtEntry Struct (16 bytes per hash bucket) ---
%define PFX_HT_KEY              0       ; u64 (0 = empty bucket)
%define PFX_HT_SLOT             8       ; u32 slot_id
%define PFX_HT_LEN              12      ; u32 tok_len
%define PFX_HT_SIZE             16

; --- PfxLenEntry Struct (8 bytes per distinct cached length) ---
%define PFX_LE_LEN              0       ; u32 tok_len
%define PFX_LE_CNT              4       ; u32 number of cached slots at this length
%define PFX_LE_SIZE             8

; --- PfxStats Struct (80 bytes, ABI-compatible) ---
%define PFX_ST_RAM_ALLOC        0       ; u64
%define PFX_ST_MAX_SLOTS        8       ; u32
%define PFX_ST_CACHED           12      ; u32
%define PFX_ST_HANDLES          16      ; u32
%define PFX_ST_FREE_SLOTS       20      ; u32
%define PFX_ST_MAX_KV_BLKS      24      ; u32
%define PFX_ST_FREE_KV_BLKS     28      ; u32
%define PFX_ST_HITS             32      ; u64
%define PFX_ST_MISSES           40      ; u64
%define PFX_ST_EVICTIONS        48      ; u64
%define PFX_ST_COW_SPLITS       56      ; u64
%define PFX_ST_DMA_SAVED        64      ; u64
%define PFX_ST_DMA_RESTORED     72      ; u64
%define PFX_ST_SIZE             80

; --- PfxCtx Struct (384 bytes, caller-allocated in .bss or stack) ---
%define PFX_CTX_ARENA           0       ; u64 base pointer
%define PFX_CTX_ABYTES          8       ; u64 logical arena bytes
%define PFX_CTX_OWNS_MMAP       16      ; u32 (1 if pfx_init mmap'd)
%define PFX_CTX_N_RANKS         20      ; u32 (1 or 2)
%define PFX_CTX_GDN_BYTES       24      ; u64 per-rank GDN bytes (64B-aligned)
%define PFX_CTX_GDN_RAW_BYTES   32      ; u64 exact user-requested GDN bytes
%define PFX_CTX_KV_BLK_BYTES    40      ; u64 per-rank KV block bytes (64B-aligned)
%define PFX_CTX_KV_RAW_BYTES    48      ; u64 exact user-requested KV block bytes
%define PFX_CTX_BLK_TOKS        56      ; u32
%define PFX_CTX_MAX_SLOTS       60      ; u32
%define PFX_CTX_MAX_KV_BLKS     64      ; u32
%define PFX_CTX_MAX_BLKS_SLOT   68      ; u32
%define PFX_CTX_MAX_TOKS_SLOT   72      ; u32
%define PFX_CTX_HT_CAP          76      ; u32 power-of-2 hash capacity
%define PFX_CTX_HT_MASK         80      ; u32 ht_cap - 1
%define PFX_CTX_FREE_HEAD       84      ; u32 free slot head
%define PFX_CTX_LRU_HEAD        88      ; u32 MRU head (CACHED only)
%define PFX_CTX_LRU_TAIL        92      ; u32 LRU tail (eviction victim)
%define PFX_CTX_MAX_CACHED_LEN  96      ; u32 exact max cached prefix token length
%define PFX_CTX_KV_FREE_TOP     100     ; u32 count of free physical KV blocks
%define PFX_CTX_SEQ             104     ; u64 monotonic clock
%define PFX_CTX_SLOTS_PTR       112     ; u64 PfxSlot[max_slots]
%define PFX_CTX_HT_PTR          120     ; u64 PfxHtEntry[ht_cap]
%define PFX_CTX_KV_REFS_PTR     128     ; u64 u32[max_kv_blks]
%define PFX_CTX_KV_FREE_PTR     136     ; u64 u32[max_kv_blks]
%define PFX_CTX_KV_DATA_PTR     144     ; u64 byte[max_kv_blks][n_ranks][kv_blk_bytes]
%define PFX_CTX_DMA             152     ; 64 bytes embedded PfxDmaOps (+152..+215)
%define PFX_CTX_CACHED_CNT      216     ; u32
%define PFX_CTX_HANDLE_CNT      220     ; u32
%define PFX_CTX_FREE_SLOT_CNT   224     ; u32
%define PFX_CTX_LEN_CNT         228     ; u32 distinct cached lengths in len_tbl
%define PFX_CTX_HITS            232     ; u64
%define PFX_CTX_MISSES          240     ; u64
%define PFX_CTX_EVICTIONS       248     ; u64
%define PFX_CTX_COW_SPLITS      256     ; u64
%define PFX_CTX_DMA_SAVED       264     ; u64
%define PFX_CTX_DMA_RESTORED    272     ; u64
%define PFX_CTX_LEN_BMASK_PTR   280     ; u64 u64[64] block-aligned length bitmask (512 B)
%define PFX_CTX_LEN_TBL_PTR     288     ; u64 PfxLenEntry[max_slots] sorted length directory
%define PFX_CTX_MMAP_BYTES      296     ; u64 exact length passed to SYS_mmap (for munmap)
%define PFX_CTX_ALLOC_FLAGS     304     ; u32 PFX_ALLOC_* telemetry bits
%define PFX_CTX_CFG_FLAGS       308     ; u32 saved PfxConfig.flags
%define PFX_CTX_STRIDE          312     ; u32 periodic checkpoint stride (default 2048)
%define PFX_CTX_SEM_TOK         316     ; u32 semantic boundary token ID (default 248046)
%define PFX_CTX_COW_SAVED_BLKS  320     ; u64 cumulative KV blocks COW-shared without dup/DMA
%define PFX_CTX_NS_SALT         328     ; u64 active namespace salt (Loop T / LoopCD / vision)
%define PFX_CTX_CUR_ROPE_DELTA  336     ; i32 default M-RoPE delta stamped on new checkpoints
%define PFX_CTX_PAD0            340     ; u32 reserved padding
%define PFX_CTX_SIZE            384

section .text

; ============================================================================
; 1. 64-Bit FNV-1a + SplitMix64 Prefix Hashing & Block Hash Builder
; ============================================================================

; u64 pfx_hash_extend(u64 prev_fnv [rdi], u32 tok [esi]) -> rax
pfx_hash_extend:
    mov     eax, esi
    xor     rax, rdi
    mov     rcx, PFX_FNV_PRIME
    imul    rax, rcx
    ret

; u64 pfx_hash_finalize(u64 fnv [rdi], u32 len [esi]) -> rax (guaranteed != 0)
pfx_hash_finalize:
    mov     eax, esi
    mov     rcx, PFX_SM64_GOLD
    imul    rax, rcx
    xor     rax, rdi
    mov     rcx, rax
    shr     rcx, 30
    xor     rax, rcx
    mov     rdx, PFX_SM64_M1
    imul    rax, rdx
    mov     rcx, rax
    shr     rcx, 27
    xor     rax, rcx
    mov     rdx, PFX_SM64_M2
    imul    rax, rdx
    mov     rcx, rax
    shr     rcx, 31
    xor     rax, rcx
    test    rax, rax
    jnz     .hf_nz
    mov     eax, 1
.hf_nz:
    ret

; u64 pfx_hash_tokens(const u32 *toks [rdi], u32 len [esi]) -> rax
pfx_hash_tokens:
    xor     edx, edx
; u64 pfx_hash_tokens_salted(const u32 *toks [rdi], u32 len [esi], u64 salt [rdx]) -> rax
pfx_hash_tokens_salted:
    mov     rax, PFX_FNV_OFFSET
    xor     rax, rdx
    mov     r8, PFX_FNV_PRIME
    test    rdi, rdi
    jz      .ht_fin
    xor     ecx, ecx
.ht_lp:
    cmp     ecx, esi
    jae     .ht_fin
    mov     edx, [rdi + rcx*4]
    xor     rax, rdx
    imul    rax, r8
    inc     ecx
    jmp     .ht_lp
.ht_fin:
    mov     rdi, rax
    jmp     pfx_hash_finalize

; u32 pfx_compute_blk_hashes(const u32 *toks [rdi], u32 tok_len [esi],
;                            u32 blk_toks [edx], u64 *out_blk_fnv [rcx]) -> eax (n_blocks)
; Computes rolling FNV-1a hashes at every full blk_toks boundary (salt = 0).
pfx_compute_blk_hashes:
    mov     r8, rcx
    xor     ecx, ecx
; u32 pfx_compute_blk_hashes_salted(const u32 *toks [rdi], u32 tok_len [esi],
;                                   u32 blk_toks [edx], u64 salt [rcx],
;                                   u64 *out_blk_fnv [r8]) -> eax (n_blocks)
pfx_compute_blk_hashes_salted:
    test    rdi, rdi
    jz      .cbh_zero
    test    r8, r8
    jz      .cbh_zero
    test    edx, edx
    jnz     .cbh_bt_ok
    mov     edx, PFX_DEFAULT_BLK_TOKS
.cbh_bt_ok:
    mov     r9d, edx
    mov     eax, esi
    xor     edx, edx
    div     r9d
    test    eax, eax
    jz      .cbh_zero
    mov     r10d, eax
    mov     r11, PFX_FNV_OFFSET
    xor     r11, rcx
    mov     rsi, PFX_FNV_PRIME
    mov     rcx, r8
    xor     r8d, r8d
.cbh_blk_lp:
    cmp     r8d, r10d
    jae     .cbh_done
    mov     edx, r9d
.cbh_tok_lp:
    mov     eax, [rdi]
    xor     r11, rax
    imul    r11, rsi
    add     rdi, 4
    dec     edx
    jnz     .cbh_tok_lp
    mov     [rcx + r8*8], r11
    inc     r8d
    jmp     .cbh_blk_lp
.cbh_zero:
    xor     eax, eax
    ret
.cbh_done:
    mov     eax, r10d
    ret

; ============================================================================
; 2. Hardware Hygiene Helpers: AVX2 vmovntdq Copy, SYS_mbind NUMA, MAP_HUGETLB
; ============================================================================

; INTERNAL: _pfx_memcpy(dst [rdi], src [rsi], len [rdx])
_pfx_memcpy:
    cld
    mov     rcx, rdx
    shr     rcx, 3
    rep     movsq
    mov     rcx, rdx
    and     rcx, 7
    rep     movsb
    ret

; void pfx_memcpy_nt(void *dst [rdi], const void *src [rsi], u64 len [rdx])
; AVX2 non-temporal streaming copy (vmovdqu + 32B-aligned vmovntdq + sfence + vzeroupper).
; Bypasses L3 write-allocation (preserves 90 MiB Broadwell L3 cache during DDR4 transfers).
; 100% bit-exact for ALL lengths (0..N) and ALL dst/src alignments.
pfx_memcpy_nt:
    test    rdx, rdx
    jz      .mnt_ret
    cmp     rdx, 128
    jb      _pfx_memcpy

    ; Align dst (rdi) up to 32-byte boundary for vmovntdq
    mov     rax, rdi
    and     eax, 31
    jz      .mnt_aligned
    mov     ecx, 32
    sub     ecx, eax
    sub     rdx, rcx
    cld
    rep     movsb

.mnt_aligned:
    cmp     rdx, 128
    jb      .mnt_rem32
.mnt_lp128:
    vmovdqu ymm0, [rsi]
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    vmovntdq [rdi],      ymm0
    vmovntdq [rdi + 32], ymm1
    vmovntdq [rdi + 64], ymm2
    vmovntdq [rdi + 96], ymm3
    add     rsi, 128
    add     rdi, 128
    sub     rdx, 128
    cmp     rdx, 128
    jae     .mnt_lp128

.mnt_rem32:
    cmp     rdx, 32
    jb      .mnt_fence
.mnt_lp32:
    vmovdqu ymm0, [rsi]
    vmovntdq [rdi], ymm0
    add     rsi, 32
    add     rdi, 32
    sub     rdx, 32
    cmp     rdx, 32
    jae     .mnt_lp32

.mnt_fence:
    sfence
    vzeroupper
    test    rdx, rdx
    jz      .mnt_ret
    cld
    mov     rcx, rdx
    rep     movsb
.mnt_ret:
    ret

; INTERNAL: _pfx_copy_bulk(ctx [rdi], dst [rsi], src [rdx], len [rcx])
_pfx_copy_bulk:
    test    rcx, rcx
    jz      .cb_ret
    mov     r8d, [rdi + PFX_CTX_CFG_FLAGS]
    mov     rdi, rsi
    mov     rsi, rdx
    mov     rdx, rcx
    test    r8d, PFX_CFGF_NO_NT_COPY
    jnz     _pfx_memcpy
    cmp     rdx, 4096
    jb      _pfx_memcpy
    jmp     pfx_memcpy_nt
.cb_ret:
    ret

; i64 pfx_numa_bind_node(void *ptr [rdi], u64 len [rsi], u32 node_id [edx]) -> rax (0 ok, <0 errno)
pfx_numa_bind_node:
    sub     rsp, 24
    test    rdi, rdi
    jz      .nb_inv
    test    rsi, rsi
    jz      .nb_inv
    cmp     edx, 63
    ja      .nb_inv

    mov     rax, rdi
    and     rax, 4095
    sub     rdi, rax
    add     rsi, rax
    jc      .nb_inv
    add     rsi, 4095
    jc      .nb_inv
    and     rsi, ~4095

    mov     ecx, edx
    mov     eax, 1
    shl     rax, cl
    mov     [rsp + 0], rax
    mov     [rsp + 8], rdi
    mov     [rsp + 16], rsi

    mov     edx, MPOL_BIND
    lea     r10, [rsp + 0]
    mov     r8d, 65
    xor     r9d, r9d
    mov     eax, SYS_mbind
    syscall
    test    rax, rax
    jns     .nb_done

    mov     rdi, [rsp + 8]
    mov     rsi, [rsp + 16]
    mov     edx, MPOL_PREFERRED
    lea     r10, [rsp + 0]
    mov     r8d, 65
    xor     r9d, r9d
    mov     eax, SYS_mbind
    syscall
    jmp     .nb_done

.nb_inv:
    mov     rax, PFX_ERR_INVALID
.nb_done:
    add     rsp, 24
    ret

; void *pfx_alloc_huge_buffer(u64 bytes [rdi], u32 numa_node [esi],
;                             u32 *out_flags [rdx], u64 *out_mapped_bytes [rcx]) -> rax or NULL
pfx_alloc_huge_buffer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    test    rdi, rdi
    jz      .ahb_fail
    mov     r12, rdi
    mov     r13d, esi
    mov     r14, rdx
    mov     r15, rcx
    xor     ebx, ebx

    mov     rbp, r12
    add     rbp, PFX_HUGEPAGE_2M - 1
    jc      .ahb_fail
    and     rbp, ~(PFX_HUGEPAGE_2M - 1)
    xor     edi, edi
    mov     rsi, rbp
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON | MAP_HUGETLB
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jb      .ahb_got_huge

    mov     rbp, r12
    cmp     rbp, PFX_HUGEPAGE_2M
    jb      .ahb_4k_round
    add     rbp, PFX_HUGEPAGE_2M - 1
    jc      .ahb_fail
    and     rbp, ~(PFX_HUGEPAGE_2M - 1)
    jmp     .ahb_do_anon
.ahb_4k_round:
    add     rbp, 4095
    jc      .ahb_fail
    and     rbp, ~4095
.ahb_do_anon:
    xor     edi, edi
    mov     rsi, rbp
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .ahb_fail

    mov     r12, rax
    mov     rdi, r12
    mov     rsi, rbp
    mov     edx, MADV_HUGEPAGE
    mov     eax, SYS_madvise
    syscall
    test    rax, rax
    js      .ahb_numa
    or      ebx, PFX_ALLOC_THP
    jmp     .ahb_numa

.ahb_got_huge:
    mov     r12, rax
    or      ebx, PFX_ALLOC_HUGETLB

.ahb_numa:
    cmp     r13d, PFX_INVALID_ID
    je      .ahb_out
    mov     rdi, r12
    mov     rsi, rbp
    mov     edx, r13d
    call    pfx_numa_bind_node
    test    rax, rax
    js      .ahb_out
    or      ebx, PFX_ALLOC_NUMA_BOUND

.ahb_out:
    test    r14, r14
    jz      .ahb_no_flg
    mov     [r14], ebx
.ahb_no_flg:
    test    r15, r15
    jz      .ahb_no_sz
    mov     [r15], rbp
.ahb_no_sz:
    mov     rax, r12
    jmp     .ahb_ret

.ahb_fail:
    xor     eax, eax
.ahb_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void pfx_free_huge_buffer(void *ptr [rdi], u64 mapped_bytes [rsi])
pfx_free_huge_buffer:
    test    rdi, rdi
    jz      .fhb_done
    test    rsi, rsi
    jz      .fhb_done
    mov     eax, SYS_munmap
    syscall
.fhb_done:
    ret

; ============================================================================
; 3. Internal Helpers (Slot Ptr, Length Bitmask/Dir, LRU, Hash Table, COW, DMA)
; ============================================================================

; INTERNAL: _pfx_slot_ptr(ctx [rdi], slot_id [esi]) -> rax = &slots[slot_id]
_pfx_slot_ptr:
    mov     eax, esi
    imul    rax, rax, PFX_SL_SIZE
    add     rax, [rdi + PFX_CTX_SLOTS_PTR]
    ret

; INTERNAL: _pfx_len_bmask_set(ctx [rdi], tok_len [esi])
_pfx_len_bmask_set:
    mov     ecx, [rdi + PFX_CTX_BLK_TOKS]
    test    ecx, ecx
    jz      .lbs_done
    mov     eax, esi
    xor     edx, edx
    div     ecx
    test    edx, edx
    jnz     .lbs_done
    test    eax, eax
    jz      .lbs_done
    cmp     eax, PFX_LEN_BMASK_WORDS * 64
    ja      .lbs_done
    dec     eax
    mov     r8, [rdi + PFX_CTX_LEN_BMASK_PTR]
    mov     ecx, eax
    shr     eax, 6
    and     ecx, 63
    mov     r9d, 1
    shl     r9, cl
    or      [r8 + rax*8], r9
.lbs_done:
    ret

; INTERNAL: _pfx_len_bmask_clr(ctx [rdi], tok_len [esi])
_pfx_len_bmask_clr:
    mov     ecx, [rdi + PFX_CTX_BLK_TOKS]
    test    ecx, ecx
    jz      .lbc_done
    mov     eax, esi
    xor     edx, edx
    div     ecx
    test    edx, edx
    jnz     .lbc_done
    test    eax, eax
    jz      .lbc_done
    cmp     eax, PFX_LEN_BMASK_WORDS * 64
    ja      .lbc_done
    dec     eax
    mov     r8, [rdi + PFX_CTX_LEN_BMASK_PTR]
    mov     ecx, eax
    shr     eax, 6
    and     ecx, 63
    mov     r9d, 1
    shl     r9, cl
    not     r9
    and     [r8 + rax*8], r9
.lbc_done:
    ret

; INTERNAL: _pfx_len_add(ctx [rdi], tok_len [esi])
_pfx_len_add:
    test    esi, esi
    jz      .la_done
    mov     r8, [rdi + PFX_CTX_LEN_TBL_PTR]
    test    r8, r8
    jz      .la_done
    mov     r9d, [rdi + PFX_CTX_LEN_CNT]

    xor     eax, eax
    mov     ecx, r9d
.la_bs:
    cmp     eax, ecx
    jae     .la_bs_end
    lea     edx, [eax + ecx]
    shr     edx, 1
    cmp     [r8 + rdx*8 + PFX_LE_LEN], esi
    jb      .la_go_hi
    mov     ecx, edx
    jmp     .la_bs
.la_go_hi:
    lea     eax, [edx + 1]
    jmp     .la_bs

.la_bs_end:
    cmp     eax, r9d
    jae     .la_insert
    cmp     [r8 + rax*8 + PFX_LE_LEN], esi
    jne     .la_insert
    inc     dword [r8 + rax*8 + PFX_LE_CNT]
    ret

.la_insert:
    cmp     r9d, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .la_done
    mov     ecx, r9d
.la_sh:
    cmp     ecx, eax
    jbe     .la_put
    mov     r10, [r8 + rcx*8 - 8]
    mov     [r8 + rcx*8], r10
    dec     ecx
    jmp     .la_sh
.la_put:
    mov     [r8 + rax*8 + PFX_LE_LEN], esi
    mov     dword [r8 + rax*8 + PFX_LE_CNT], 1
    inc     r9d
    mov     [rdi + PFX_CTX_LEN_CNT], r9d
    mov     edx, [r8 + r9*8 - 8 + PFX_LE_LEN]
    mov     [rdi + PFX_CTX_MAX_CACHED_LEN], edx
    jmp     _pfx_len_bmask_set
.la_done:
    ret

; INTERNAL: _pfx_len_del(ctx [rdi], tok_len [esi])
_pfx_len_del:
    test    esi, esi
    jz      .ld_done
    mov     r8, [rdi + PFX_CTX_LEN_TBL_PTR]
    test    r8, r8
    jz      .ld_done
    mov     r9d, [rdi + PFX_CTX_LEN_CNT]
    test    r9d, r9d
    jz      .ld_done

    xor     eax, eax
    mov     ecx, r9d
.ld_bs:
    cmp     eax, ecx
    jae     .ld_bs_end
    lea     edx, [eax + ecx]
    shr     edx, 1
    cmp     [r8 + rdx*8 + PFX_LE_LEN], esi
    jb      .ld_go_hi
    mov     ecx, edx
    jmp     .ld_bs
.ld_go_hi:
    lea     eax, [edx + 1]
    jmp     .ld_bs

.ld_bs_end:
    cmp     eax, r9d
    jae     .ld_done
    cmp     [r8 + rax*8 + PFX_LE_LEN], esi
    jne     .ld_done
    mov     edx, [r8 + rax*8 + PFX_LE_CNT]
    cmp     edx, 1
    jbe     .ld_remove
    dec     edx
    mov     [r8 + rax*8 + PFX_LE_CNT], edx
    ret

.ld_remove:
    dec     r9d
    mov     ecx, eax
.ld_sh:
    cmp     ecx, r9d
    jae     .ld_upd
    mov     r10, [r8 + rcx*8 + 8]
    mov     [r8 + rcx*8], r10
    inc     ecx
    jmp     .ld_sh
.ld_upd:
    mov     [rdi + PFX_CTX_LEN_CNT], r9d
    test    r9d, r9d
    jnz     .ld_set_max
    mov     dword [rdi + PFX_CTX_MAX_CACHED_LEN], 0
    jmp     _pfx_len_bmask_clr
.ld_set_max:
    mov     edx, [r8 + r9*8 - 8 + PFX_LE_LEN]
    mov     [rdi + PFX_CTX_MAX_CACHED_LEN], edx
    jmp     _pfx_len_bmask_clr
.ld_done:
    ret

; INTERNAL: _pfx_lru_unlink(ctx [rdi], slot_id [esi])
_pfx_lru_unlink:
    mov     r8d, esi
    call    _pfx_slot_ptr
    mov     r9d, [rax + PFX_SL_LRU_PREV]
    mov     r10d, [rax + PFX_SL_LRU_NEXT]
    mov     dword [rax + PFX_SL_LRU_PREV], PFX_INVALID_ID
    mov     dword [rax + PFX_SL_LRU_NEXT], PFX_INVALID_ID

    cmp     r9d, PFX_INVALID_ID
    je      .lu_was_head
    mov     eax, r9d
    imul    rax, rax, PFX_SL_SIZE
    add     rax, [rdi + PFX_CTX_SLOTS_PTR]
    mov     [rax + PFX_SL_LRU_NEXT], r10d
    jmp     .lu_chk_tail
.lu_was_head:
    cmp     [rdi + PFX_CTX_LRU_HEAD], r8d
    jne     .lu_chk_tail
    mov     [rdi + PFX_CTX_LRU_HEAD], r10d

.lu_chk_tail:
    cmp     r10d, PFX_INVALID_ID
    je      .lu_was_tail
    mov     eax, r10d
    imul    rax, rax, PFX_SL_SIZE
    add     rax, [rdi + PFX_CTX_SLOTS_PTR]
    mov     [rax + PFX_SL_LRU_PREV], r9d
    ret
.lu_was_tail:
    cmp     [rdi + PFX_CTX_LRU_TAIL], r8d
    jne     .lu_done
    mov     [rdi + PFX_CTX_LRU_TAIL], r9d
.lu_done:
    ret

; INTERNAL: _pfx_lru_push_head(ctx [rdi], slot_id [esi])
_pfx_lru_push_head:
    mov     r8d, esi
    call    _pfx_slot_ptr
    mov     r9d, [rdi + PFX_CTX_LRU_HEAD]
    mov     dword [rax + PFX_SL_LRU_PREV], PFX_INVALID_ID
    mov     [rax + PFX_SL_LRU_NEXT], r9d
    inc     qword [rdi + PFX_CTX_SEQ]
    mov     rcx, [rdi + PFX_CTX_SEQ]
    mov     [rax + PFX_SL_LAST_SEQ], rcx
    mov     [rdi + PFX_CTX_LRU_HEAD], r8d
    cmp     r9d, PFX_INVALID_ID
    je      .lp_empty
    mov     eax, r9d
    imul    rax, rax, PFX_SL_SIZE
    add     rax, [rdi + PFX_CTX_SLOTS_PTR]
    mov     [rax + PFX_SL_LRU_PREV], r8d
    ret
.lp_empty:
    mov     [rdi + PFX_CTX_LRU_TAIL], r8d
    ret

; INTERNAL: _pfx_ht_insert(ctx [rdi], key [rsi], slot_id [edx], tok_len [ecx]) -> eax (0 ok, -1 full)
_pfx_ht_insert:
    mov     r8, [rdi + PFX_CTX_HT_PTR]
    mov     r9d, [rdi + PFX_CTX_HT_MASK]
    mov     eax, esi
    and     eax, r9d
    mov     r10d, [rdi + PFX_CTX_HT_CAP]
.hi_lp:
    test    r10d, r10d
    jz      .hi_full
    mov     r11, rax
    shl     r11, 4
    cmp     qword [r8 + r11 + PFX_HT_KEY], 0
    je      .hi_put
    cmp     [r8 + r11 + PFX_HT_SLOT], edx
    je      .hi_put
    inc     eax
    and     eax, r9d
    dec     r10d
    jmp     .hi_lp
.hi_put:
    mov     [r8 + r11 + PFX_HT_KEY], rsi
    mov     [r8 + r11 + PFX_HT_SLOT], edx
    mov     [r8 + r11 + PFX_HT_LEN], ecx
    xor     eax, eax
    ret
.hi_full:
    mov     eax, -1
    ret

; INTERNAL: _pfx_ht_remove(ctx [rdi], key [rsi], slot_id [edx])
_pfx_ht_remove:
    push    rbx
    push    r12
    mov     r8, [rdi + PFX_CTX_HT_PTR]
    mov     r9d, [rdi + PFX_CTX_HT_MASK]
    mov     eax, esi
    and     eax, r9d
    mov     r10d, [rdi + PFX_CTX_HT_CAP]
.hr_find:
    test    r10d, r10d
    jz      .hr_done
    mov     r11, rax
    shl     r11, 4
    mov     rcx, [r8 + r11 + PFX_HT_KEY]
    test    rcx, rcx
    jz      .hr_done
    cmp     rcx, rsi
    jne     .hr_next
    cmp     [r8 + r11 + PFX_HT_SLOT], edx
    je      .hr_found
.hr_next:
    inc     eax
    and     eax, r9d
    dec     r10d
    jmp     .hr_find

.hr_found:
    mov     ebx, eax
.hr_shift:
    lea     ecx, [ebx + 1]
    and     ecx, r9d
.hr_scan:
    mov     r11, rcx
    shl     r11, 4
    mov     r12, [r8 + r11 + PFX_HT_KEY]
    test    r12, r12
    jz      .hr_clear_hole
    mov     r10d, r12d
    and     r10d, r9d
    mov     eax, ebx
    sub     eax, r10d
    and     eax, r9d
    mov     edx, ecx
    sub     edx, r10d
    and     edx, r9d
    cmp     eax, edx
    jae     .hr_scan_next
    mov     r10, rbx
    shl     r10, 4
    mov     [r8 + r10 + PFX_HT_KEY], r12
    mov     rax, [r8 + r11 + PFX_HT_SLOT]
    mov     [r8 + r10 + PFX_HT_SLOT], rax
    mov     ebx, ecx
.hr_scan_next:
    inc     ecx
    and     ecx, r9d
    jmp     .hr_scan

.hr_clear_hole:
    mov     r10, rbx
    shl     r10, 4
    mov     qword [r8 + r10 + PFX_HT_KEY], 0
    mov     dword [r8 + r10 + PFX_HT_SLOT], PFX_INVALID_ID
    mov     dword [r8 + r10 + PFX_HT_LEN], 0
.hr_done:
    pop     r12
    pop     rbx
    ret

; INTERNAL: _pfx_tok_eq(a [rdi], b [rsi], n_toks [ecx]) -> eax (1 equal, 0 mismatch)
; AVX2 8-token/iter exact comparator (preserves r8..r11, rdx, and callee-saved regs).
_pfx_tok_eq:
    cmp     ecx, 8
    jb      .te_tail
.te_lp8:
    vmovdqu ymm0, [rdi]
    vpcmpeqd ymm0, ymm0, [rsi]
    vpmovmskb eax, ymm0
    cmp     eax, -1
    jne     .te_neq_avx
    add     rdi, 32
    add     rsi, 32
    sub     ecx, 8
    cmp     ecx, 8
    jae     .te_lp8
    vzeroupper
.te_tail:
    test    ecx, ecx
    jz      .te_eq
.te_lp1:
    mov     eax, [rdi]
    cmp     eax, [rsi]
    jne     .te_neq
    add     rdi, 4
    add     rsi, 4
    dec     ecx
    jnz     .te_lp1
.te_eq:
    mov     eax, 1
    ret
.te_neq_avx:
    vzeroupper
.te_neq:
    xor     eax, eax
    ret

; INTERNAL: _pfx_ht_find(ctx [rdi], key [rsi], toks [rdx], tok_len [ecx]) -> eax (slot_id or PFX_INVALID_ID)
_pfx_ht_find:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    mov     rbp, [rbx + PFX_CTX_HT_PTR]
    mov     r9d, [rbx + PFX_CTX_HT_MASK]
    mov     r8d, r12d
    and     r8d, r9d
    mov     r10d, [rbx + PFX_CTX_HT_CAP]
.hf_lp:
    test    r10d, r10d
    jz      .hf_miss
    mov     rax, r8
    shl     rax, 4
    mov     rcx, [rbp + rax + PFX_HT_KEY]
    test    rcx, rcx
    jz      .hf_miss
    cmp     rcx, r12
    jne     .hf_next
    cmp     [rbp + rax + PFX_HT_LEN], r14d
    jne     .hf_next
    mov     esi, [rbp + rax + PFX_HT_SLOT]
    mov     rdi, rbx
    call    _pfx_slot_ptr
    mov     rcx, [rax + PFX_SL_NS_SALT]
    cmp     rcx, [rbx + PFX_CTX_NS_SALT]
    jne     .hf_next
    mov     rdi, [rbx + PFX_CTX_ARENA]
    add     rdi, [rax + PFX_SL_TOK_OFF]
    mov     rsi, r13
    mov     ecx, r14d
    call    _pfx_tok_eq
    test    eax, eax
    jnz     .hf_hit
.hf_next:
    inc     r8d
    and     r8d, r9d
    dec     r10d
    jmp     .hf_lp
.hf_hit:
    mov     rax, r8
    shl     rax, 4
    mov     eax, [rbp + rax + PFX_HT_SLOT]
    jmp     .hf_ret
.hf_miss:
    mov     eax, PFX_INVALID_ID
.hf_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _pfx_kv_block_ptr(ctx [rdi], phys_blk [esi], rank [edx]) -> rax
_pfx_kv_block_ptr:
    mov     eax, esi
    mov     ecx, [rdi + PFX_CTX_N_RANKS]
    imul    rax, rcx
    mov     ecx, edx
    add     rax, rcx
    imul    rax, [rdi + PFX_CTX_KV_BLK_BYTES]
    add     rax, [rdi + PFX_CTX_KV_DATA_PTR]
    ret

; INTERNAL: _pfx_kv_alloc_blk(ctx [rdi]) -> eax (phys_blk or PFX_INVALID_ID)
_pfx_kv_alloc_blk:
    mov     ecx, [rdi + PFX_CTX_KV_FREE_TOP]
    test    ecx, ecx
    jz      .ka_empty
    dec     ecx
    mov     [rdi + PFX_CTX_KV_FREE_TOP], ecx
    mov     rdx, [rdi + PFX_CTX_KV_FREE_PTR]
    mov     eax, [rdx + rcx*4]
    mov     r8, [rdi + PFX_CTX_KV_REFS_PTR]
    mov     dword [r8 + rax*4], 1
    ret
.ka_empty:
    mov     eax, PFX_INVALID_ID
    ret

; INTERNAL: _pfx_kv_release_blk(ctx [rdi], phys_blk [esi])
_pfx_kv_release_blk:
    cmp     esi, [rdi + PFX_CTX_MAX_KV_BLKS]
    jae     .kr_done
    mov     r8, [rdi + PFX_CTX_KV_REFS_PTR]
    mov     eax, [r8 + rsi*4]
    test    eax, eax
    jz      .kr_done
    dec     eax
    mov     [r8 + rsi*4], eax
    jnz     .kr_done
    mov     ecx, [rdi + PFX_CTX_KV_FREE_TOP]
    mov     rdx, [rdi + PFX_CTX_KV_FREE_PTR]
    mov     [rdx + rcx*4], esi
    inc     ecx
    mov     [rdi + PFX_CTX_KV_FREE_TOP], ecx
.kr_done:
    ret

; INTERNAL: _pfx_release_slot_kv(ctx [rdi], slot_ptr [rsi])
_pfx_release_slot_kv:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, [r12 + PFX_SL_N_KV_BLKS]
    test    r13d, r13d
    jz      .rsk_done
    mov     r14, [rbx + PFX_CTX_ARENA]
    add     r14, [r12 + PFX_SL_KV_TBL_OFF]
    xor     ecx, ecx
.rsk_lp:
    cmp     ecx, r13d
    jae     .rsk_clr
    push    rcx
    mov     esi, [r14 + rcx*4]
    mov     rdi, rbx
    call    _pfx_kv_release_blk
    pop     rcx
    inc     ecx
    jmp     .rsk_lp
.rsk_clr:
    mov     dword [r12 + PFX_SL_N_KV_BLKS], 0
.rsk_done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _pfx_evict_one_lru(ctx [rdi]) -> eax (evicted slot_id or PFX_INVALID_ID)
_pfx_evict_one_lru:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12d, [rbx + PFX_CTX_LRU_TAIL]
    mov     r14d, PFX_INVALID_ID
    mov     r15d, 0xFFFFFFFF
    xor     ebp, ebp
.ev_walk:
    cmp     r12d, PFX_INVALID_ID
    je      .ev_pick
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_slot_ptr
    mov     r13, rax
    cmp     dword [r13 + PFX_SL_STATE], PFX_SLOT_CACHED
    jne     .ev_step_prev
    cmp     dword [r13 + PFX_SL_REFCNT], 0
    jne     .ev_step_prev
    test    dword [r13 + PFX_SL_FLAGS], PFX_SLF_DMA_INFLIGHT
    jnz     .ev_step_prev

    mov     eax, [r13 + PFX_SL_HIT_COUNT]
    test    dword [r13 + PFX_SL_FLAGS], PFX_SLF_SEMANTIC | PFX_SLF_PROMPT_END | PFX_SLF_COALESCE
    jz      .ev_sc_ok
    cmp     eax, 0xFFFFFFFE
    jae     .ev_sc_ok
    inc     eax
.ev_sc_ok:
    cmp     eax, r15d
    jae     .ev_chk_win
    mov     r15d, eax
    mov     r14d, r12d
    test    eax, eax
    jz      .ev_pick
.ev_chk_win:
    inc     ebp
    cmp     ebp, PFX_EVICT_LFU_WINDOW
    jae     .ev_pick
.ev_step_prev:
    mov     r12d, [r13 + PFX_SL_LRU_PREV]
    jmp     .ev_walk

.ev_pick:
    cmp     r14d, PFX_INVALID_ID
    je      .ev_none
    mov     r12d, r14d
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_slot_ptr
    mov     r13, rax

    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_unlink

    mov     rdi, rbx
    mov     rsi, [r13 + PFX_SL_HASH]
    mov     edx, r12d
    call    _pfx_ht_remove

    mov     rdi, rbx
    mov     esi, [r13 + PFX_SL_TOK_LEN]
    call    _pfx_len_del

    mov     rdi, rbx
    mov     rsi, r13
    call    _pfx_release_slot_kv

    mov     dword [r13 + PFX_SL_STATE], PFX_SLOT_FREE
    mov     qword [r13 + PFX_SL_HASH], 0
    mov     dword [r13 + PFX_SL_TOK_LEN], 0
    mov     dword [r13 + PFX_SL_PARENT], PFX_INVALID_ID
    mov     dword [r13 + PFX_SL_HIT_COUNT], 0
    mov     dword [r13 + PFX_SL_FLAGS], 0
    mov     qword [r13 + PFX_SL_NS_SALT], 0
    mov     dword [r13 + PFX_SL_ROPE_DELTA], 0
    dec     dword [rbx + PFX_CTX_CACHED_CNT]
    inc     qword [rbx + PFX_CTX_EVICTIONS]
    mov     eax, r12d
    jmp     .ev_ret
.ev_none:
    mov     eax, PFX_INVALID_ID
.ev_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _pfx_alloc_slot(ctx [rdi]) -> eax (slot_id or PFX_INVALID_ID)
_pfx_alloc_slot:
    mov     eax, [rdi + PFX_CTX_FREE_HEAD]
    cmp     eax, PFX_INVALID_ID
    je      .as_evict
    push    rax
    mov     esi, eax
    call    _pfx_slot_ptr
    mov     ecx, [rax + PFX_SL_NEXT_FREE]
    mov     [rdi + PFX_CTX_FREE_HEAD], ecx
    mov     dword [rax + PFX_SL_NEXT_FREE], PFX_INVALID_ID
    dec     dword [rdi + PFX_CTX_FREE_SLOT_CNT]
    pop     rax
    ret
.as_evict:
    jmp     _pfx_evict_one_lru

; INTERNAL: _pfx_free_slot_push(ctx [rdi], slot_id [esi])
_pfx_free_slot_push:
    mov     r8d, esi
    call    _pfx_slot_ptr
    mov     dword [rax + PFX_SL_STATE], PFX_SLOT_FREE
    mov     dword [rax + PFX_SL_REFCNT], 0
    mov     qword [rax + PFX_SL_HASH], 0
    mov     dword [rax + PFX_SL_TOK_LEN], 0
    mov     dword [rax + PFX_SL_N_KV_BLKS], 0
    mov     dword [rax + PFX_SL_PARENT], PFX_INVALID_ID
    mov     dword [rax + PFX_SL_HIT_COUNT], 0
    mov     dword [rax + PFX_SL_FLAGS], 0
    mov     qword [rax + PFX_SL_NS_SALT], 0
    mov     dword [rax + PFX_SL_ROPE_DELTA], 0
    mov     ecx, [rdi + PFX_CTX_FREE_HEAD]
    mov     [rax + PFX_SL_NEXT_FREE], ecx
    mov     [rdi + PFX_CTX_FREE_HEAD], r8d
    inc     dword [rdi + PFX_CTX_FREE_SLOT_CNT]
    ret

; INTERNAL: _pfx_ensure_kv_blocks(ctx [rdi], needed [esi]) -> eax (0 ok, -2 OOM)
_pfx_ensure_kv_blocks:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12d, esi
.ekv_lp:
    cmp     [rbx + PFX_CTX_KV_FREE_TOP], r12d
    jae     .ekv_ok
    mov     rdi, rbx
    call    _pfx_evict_one_lru
    cmp     eax, PFX_INVALID_ID
    je      .ekv_oom
    mov     rdi, rbx
    mov     esi, eax
    call    _pfx_free_slot_push
    jmp     .ekv_lp
.ekv_ok:
    xor     eax, eax
    jmp     .ekv_ret
.ekv_oom:
    mov     eax, PFX_ERR_OOM
.ekv_ret:
    pop     r12
    pop     rbx
    ret

; INTERNAL: _pfx_dma_xfer_rank(ctx [rdi], rank [esi], host_ptr [rdx],
;                              gpu_va [rcx], nbytes [r8], is_restore_h2d [r9d]) -> eax (0 ok)
_pfx_dma_xfer_rank:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     rbx, rdi
    mov     ebp, esi
    mov     r12, rdx
    mov     r13, rcx
    mov     r14, r8
    mov     [rsp + 16], r9d

    test    r14, r14
    jz      .dx_ok
    test    r13, r13
    jz      .dx_ok

    mov     r15, [rbx + PFX_CTX_DMA + PFX_DMA_COPY]
    test    r15, r15
    jz      .dx_host_fallback

    mov     rax, [rbx + PFX_CTX_DMA + PFX_DMA_SET_ACTIVE]
    test    rax, rax
    jz      .dx_no_setact
    mov     edi, ebp
    call    rax
.dx_no_setact:
    test    dword [rbx + PFX_CTX_DMA + PFX_DMA_FLAGS], 1
    jnz     .dx_direct_dma
    mov     rax, [rbx + PFX_CTX_DMA + PFX_DMA_STAGE0]
    test    ebp, ebp
    jz      .dx_st_ok
    mov     rax, [rbx + PFX_CTX_DMA + PFX_DMA_STAGE1]
.dx_st_ok:
    mov     [rsp + 0], rax
    mov     rcx, [rbx + PFX_CTX_DMA + PFX_DMA_STAGE_BYTES]
    test    rax, rax
    jz      .dx_direct_dma
    test    rcx, rcx
    jz      .dx_direct_dma
    mov     [rsp + 8], rcx

.dx_chunk_lp:
    test    r14, r14
    jz      .dx_ok
    mov     rbp, [rsp + 8]
    cmp     r14, rbp
    cmovb   rbp, r14

    cmp     dword [rsp + 16], 0
    jne     .dx_h2d_chunk

    mov     rdi, [rsp + 0]
    mov     rsi, r13
    mov     rdx, rbp
    call    r15
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, [rsp + 0]
    mov     rcx, rbp
    call    _pfx_copy_bulk
    add     [rbx + PFX_CTX_DMA_SAVED], rbp
    jmp     .dx_chunk_adv

.dx_h2d_chunk:
    mov     rdi, rbx
    mov     rsi, [rsp + 0]
    mov     rdx, r12
    mov     rcx, rbp
    call    _pfx_copy_bulk
    mov     rdi, r13
    mov     rsi, [rsp + 0]
    mov     rdx, rbp
    call    r15
    add     [rbx + PFX_CTX_DMA_RESTORED], rbp

.dx_chunk_adv:
    add     r12, rbp
    add     r13, rbp
    sub     r14, rbp
    jmp     .dx_chunk_lp

.dx_direct_dma:
    cmp     dword [rsp + 16], 0
    jne     .dx_dir_h2d
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    r15
    add     [rbx + PFX_CTX_DMA_SAVED], r14
    jmp     .dx_ok
.dx_dir_h2d:
    mov     rdi, r13
    mov     rsi, r12
    mov     rdx, r14
    call    r15
    add     [rbx + PFX_CTX_DMA_RESTORED], r14
    jmp     .dx_ok

.dx_host_fallback:
    cmp     dword [rsp + 16], 0
    jne     .dx_fb_h2d
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    mov     rcx, r14
    call    _pfx_copy_bulk
    add     [rbx + PFX_CTX_DMA_SAVED], r14
    jmp     .dx_ok
.dx_fb_h2d:
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r12
    mov     rcx, r14
    call    _pfx_copy_bulk
    add     [rbx + PFX_CTX_DMA_RESTORED], r14

.dx_ok:
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 4. Public Lifecycle API: pfx_init, pfx_destroy, pfx_stats
; ============================================================================

; i64 pfx_init(PfxCtx *ctx [rdi], const PfxConfig *cfg [rsi], const PfxDmaOps *dma [rdx])
pfx_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56

    test    rdi, rdi
    jz      .pi_inv
    test    rsi, rsi
    jz      .pi_inv

    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx

    cld
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, PFX_CTX_SIZE / 8
    rep     stosq

    test    r12, r12
    jz      .pi_no_dma
    lea     rdi, [rbx + PFX_CTX_DMA]
    mov     rsi, r12
    mov     edx, PFX_DMA_SIZE
    call    _pfx_memcpy
.pi_no_dma:

    mov     eax, [rbp + PFX_CFG_FLAGS]
    mov     [rbx + PFX_CTX_CFG_FLAGS], eax
    test    eax, PFX_CFGF_NO_NT_COPY
    jnz     .pi_no_nt_flg
    or      dword [rbx + PFX_CTX_ALLOC_FLAGS], PFX_ALLOC_NT_AVX2
.pi_no_nt_flg:
    mov     eax, [rbp + PFX_CFG_STRIDE]
    test    eax, eax
    jnz     .pi_str_ok
    mov     eax, PFX_DEFAULT_STRIDE
.pi_str_ok:
    mov     [rbx + PFX_CTX_STRIDE], eax

    mov     eax, [rbp + PFX_CFG_SEM_TOK]
    test    eax, eax
    jnz     .pi_sem_ok
    mov     eax, PFX_TOK_IM_END
.pi_sem_ok:
    mov     [rbx + PFX_CTX_SEM_TOK], eax

    mov     eax, [rbp + PFX_CFG_N_RANKS]
    test    eax, eax
    jnz     .pi_rk_ok
    mov     eax, 2
.pi_rk_ok:
    cmp     eax, 2
    ja      .pi_inv
    mov     [rbx + PFX_CTX_N_RANKS], eax

    mov     rax, [rbp + PFX_CFG_GDN_BYTES]
    test    rax, rax
    jz      .pi_inv
    mov     [rbx + PFX_CTX_GDN_RAW_BYTES], rax
    add     rax, 63
    and     rax, ~63
    mov     [rbx + PFX_CTX_GDN_BYTES], rax

    mov     eax, [rbp + PFX_CFG_KV_BLK_BYTES]
    mov     [rbx + PFX_CTX_KV_RAW_BYTES], rax
    add     rax, 63
    and     rax, ~63
    mov     [rbx + PFX_CTX_KV_BLK_BYTES], rax

    mov     eax, [rbp + PFX_CFG_BLK_TOKS]
    test    eax, eax
    jnz     .pi_bt_ok
    mov     eax, PFX_DEFAULT_BLK_TOKS
.pi_bt_ok:
    mov     [rbx + PFX_CTX_BLK_TOKS], eax

    mov     eax, [rbp + PFX_CFG_MAX_BLKS_SLOT]
    test    eax, eax
    jnz     .pi_mbs_ok
    mov     eax, PFX_DEFAULT_MAX_BLKS
.pi_mbs_ok:
    cmp     eax, 0x01000000
    ja      .pi_inv
    mov     [rbx + PFX_CTX_MAX_BLKS_SLOT], eax

    mov     eax, [rbp + PFX_CFG_MAX_TOKS_SLOT]
    test    eax, eax
    jnz     .pi_mts_ok
    mov     eax, PFX_DEFAULT_MAX_TOKS
.pi_mts_ok:
    cmp     eax, 0x01000000
    ja      .pi_inv
    mov     [rbx + PFX_CTX_MAX_TOKS_SLOT], eax

    mov     r13d, [rbp + PFX_CFG_MAX_SLOTS]
    mov     r14d, [rbp + PFX_CFG_MAX_KV_BLKS]
    cmp     r13d, 0x01000000
    ja      .pi_inv
    cmp     r14d, 0x01000000
    ja      .pi_inv
    test    r13d, r13d
    jnz     .pi_sl_ok
    mov     rax, [rbp + PFX_CFG_RAM_BUDGET]
    test    rax, rax
    jz      .pi_inv
    and     rax, ~4095
    cmp     rax, 4096
    jb      .pi_oom
    sub     rax, PFX_LEN_BMASK_BYTES
    cmp     qword [rbx + PFX_CTX_KV_BLK_BYTES], 0
    je      .pi_sl_full_b
    shr     rax, 1
.pi_sl_full_b:
    mov     rcx, [rbx + PFX_CTX_GDN_BYTES]
    mov     edx, [rbx + PFX_CTX_N_RANKS]
    imul    rcx, rdx
    mov     edx, [rbx + PFX_CTX_MAX_BLKS_SLOT]
    mov     r8d, [rbx + PFX_CTX_MAX_TOKS_SLOT]
    add     rdx, r8
    shl     rdx, 2
    add     rcx, rdx
    add     rcx, PFX_SL_SIZE + PFX_LE_SIZE + 128
    xor     edx, edx
    div     rcx
    test    rax, rax
    jnz     .pi_sl_cap
    mov     eax, 1
.pi_sl_cap:
    cmp     rax, 65536
    jbe     .pi_sl_set
    mov     eax, 65536
.pi_sl_set:
    mov     r13d, eax
.pi_sl_ok:
    mov     [rbx + PFX_CTX_MAX_SLOTS], r13d

    mov     eax, 8
    lea     ecx, [r13d + r13d]
.pi_p2:
    cmp     eax, ecx
    jae     .pi_p2_ok
    shl     eax, 1
    jmp     .pi_p2
.pi_p2_ok:
    mov     [rbx + PFX_CTX_HT_CAP], eax
    dec     eax
    mov     [rbx + PFX_CTX_HT_MASK], eax

    mov     eax, r13d
    imul    rax, rax, PFX_SL_SIZE
    add     rax, 63
    and     rax, ~63
    mov     [rsp + 0], rax

    mov     ecx, [rbx + PFX_CTX_HT_CAP]
    shl     rcx, 4
    add     rcx, 63
    and     rcx, ~63
    mov     [rsp + 8], rcx

    mov     eax, r13d
    mov     ecx, [rbx + PFX_CTX_MAX_BLKS_SLOT]
    imul    rax, rcx
    shl     rax, 2
    add     rax, 63
    and     rax, ~63
    mov     [rsp + 16], rax

    mov     eax, r13d
    mov     ecx, [rbx + PFX_CTX_MAX_TOKS_SLOT]
    imul    rax, rcx
    shl     rax, 2
    add     rax, 63
    and     rax, ~63
    mov     [rsp + 24], rax

    mov     rax, [rbx + PFX_CTX_GDN_BYTES]
    mov     ecx, [rbx + PFX_CTX_N_RANKS]
    imul    rax, rcx
    mov     ecx, r13d
    imul    rax, rcx
    mov     [rsp + 32], rax

    mov     eax, r13d
    shl     rax, 3
    add     rax, 63
    and     rax, ~63
    mov     [rsp + 40], rax

    mov     r15, [rsp + 0]
    add     r15, [rsp + 8]
    add     r15, PFX_LEN_BMASK_BYTES
    add     r15, [rsp + 40]
    add     r15, [rsp + 16]
    add     r15, [rsp + 24]
    add     r15, [rsp + 32]

    test    r14d, r14d
    jnz     .pi_kv_ok
    cmp     qword [rbx + PFX_CTX_KV_BLK_BYTES], 0
    je      .pi_kv_ok
    mov     rax, [rbp + PFX_CFG_RAM_BUDGET]
    and     rax, ~4095
    lea     rcx, [r15 + 128]
    cmp     rax, rcx
    jbe     .pi_kv_ok
    sub     rax, rcx
    mov     rcx, [rbx + PFX_CTX_KV_BLK_BYTES]
    mov     edx, [rbx + PFX_CTX_N_RANKS]
    imul    rcx, rdx
    add     rcx, 8
    xor     edx, edx
    div     rcx
    cmp     rax, 0x01000000
    jbe     .pi_kv_set
    mov     eax, 0x01000000
.pi_kv_set:
    mov     r14d, eax
.pi_kv_ok:
    mov     [rbx + PFX_CTX_MAX_KV_BLKS], r14d

    mov     eax, r14d
    shl     rax, 2
    add     rax, 63
    and     rax, ~63
    mov     rcx, rax
    shl     rcx, 1
    mov     rdx, [rbx + PFX_CTX_KV_BLK_BYTES]
    mov     r8d, [rbx + PFX_CTX_N_RANKS]
    imul    rdx, r8
    mov     r8d, r14d
    imul    rdx, r8
    add     rcx, rdx
    add     r15, rcx

    add     r15, 4095
    and     r15, ~4095

    mov     rax, [rbp + PFX_CFG_RAM_BUDGET]
    test    rax, rax
    jz      .pi_alloc_go
    cmp     r15, rax
    ja      .pi_oom

.pi_alloc_go:
    mov     r12, [rbp + PFX_CFG_ARENA_PTR]
    test    r12, r12
    jnz     .pi_caller_arena

    mov     eax, [rbx + PFX_CTX_CFG_FLAGS]
    test    eax, PFX_CFGF_NO_HUGETLB
    jnz     .pi_mmap_4k
    test    eax, PFX_CFGF_HUGETLB
    jnz     .pi_try_huge
    cmp     r15, PFX_HUGEPAGE_2M
    jb      .pi_mmap_4k

.pi_try_huge:
    ; Mooncake #5215: widen MAP_HUGETLB allocation to exact 2 MiB boundary
    mov     rcx, r15
    add     rcx, PFX_HUGEPAGE_2M - 1
    and     rcx, ~(PFX_HUGEPAGE_2M - 1)
    test    dword [rbx + PFX_CTX_CFG_FLAGS], PFX_CFGF_HUGETLB
    jnz     .pi_do_huge
    mov     rax, [rbp + PFX_CFG_RAM_BUDGET]
    test    rax, rax
    jz      .pi_do_huge
    cmp     rcx, rax
    ja      .pi_mmap_4k
.pi_do_huge:
    mov     [rbx + PFX_CTX_MMAP_BYTES], rcx
    xor     edi, edi
    mov     rsi, rcx
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON | MAP_HUGETLB
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .pi_mmap_4k
    mov     r12, rax
    mov     dword [rbx + PFX_CTX_OWNS_MMAP], 1
    or      dword [rbx + PFX_CTX_ALLOC_FLAGS], PFX_ALLOC_HUGETLB
    jmp     .pi_post_mmap

.pi_mmap_4k:
    ; Also align >= 2 MiB THP slabs to exact 2 MiB multiple when budget allows
    mov     rcx, r15
    cmp     rcx, PFX_HUGEPAGE_2M
    jb      .pi_m4k_sz_ok
    add     rcx, PFX_HUGEPAGE_2M - 1
    and     rcx, ~(PFX_HUGEPAGE_2M - 1)
    mov     rax, [rbp + PFX_CFG_RAM_BUDGET]
    test    rax, rax
    jz      .pi_m4k_sz_ok
    cmp     rcx, rax
    jbe     .pi_m4k_sz_ok
    mov     rcx, r15
.pi_m4k_sz_ok:
    mov     [rbx + PFX_CTX_MMAP_BYTES], rcx
    xor     edi, edi
    mov     rsi, rcx
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .pi_mmap_err
    mov     r12, rax
    mov     dword [rbx + PFX_CTX_OWNS_MMAP], 1

    mov     rdi, r12
    mov     rsi, [rbx + PFX_CTX_MMAP_BYTES]
    mov     edx, MADV_HUGEPAGE
    mov     eax, SYS_madvise
    syscall
    test    rax, rax
    js      .pi_post_mmap
    or      dword [rbx + PFX_CTX_ALLOC_FLAGS], PFX_ALLOC_THP

.pi_post_mmap:
    test    dword [rbx + PFX_CTX_CFG_FLAGS], PFX_CFGF_NUMA_NODE0
    jz      .pi_have_arena
    mov     rdi, r12
    mov     rsi, [rbx + PFX_CTX_MMAP_BYTES]
    xor     edx, edx
    call    pfx_numa_bind_node
    test    rax, rax
    js      .pi_have_arena
    or      dword [rbx + PFX_CTX_ALLOC_FLAGS], PFX_ALLOC_NUMA_BOUND
    jmp     .pi_have_arena

.pi_caller_arena:
    mov     [rbx + PFX_CTX_MMAP_BYTES], r15

.pi_have_arena:
    mov     [rbx + PFX_CTX_ARENA], r12
    mov     [rbx + PFX_CTX_ABYTES], r15

    mov     rax, r12
    mov     [rbx + PFX_CTX_SLOTS_PTR], rax
    add     rax, [rsp + 0]

    mov     [rbx + PFX_CTX_HT_PTR], rax
    add     rax, [rsp + 8]

    mov     [rbx + PFX_CTX_LEN_BMASK_PTR], rax
    add     rax, PFX_LEN_BMASK_BYTES

    mov     [rbx + PFX_CTX_LEN_TBL_PTR], rax
    add     rax, [rsp + 40]

    mov     r8, rax
    add     rax, [rsp + 16]

    mov     r9, rax
    add     rax, [rsp + 24]

    mov     r10, rax
    add     rax, [rsp + 32]

    mov     [rbx + PFX_CTX_KV_REFS_PTR], rax
    mov     ecx, r14d
    shl     rcx, 2
    add     rcx, 63
    and     rcx, ~63
    add     rax, rcx
    mov     [rbx + PFX_CTX_KV_FREE_PTR], rax
    add     rax, rcx
    mov     [rbx + PFX_CTX_KV_DATA_PTR], rax

    cld
    mov     rdi, [rbx + PFX_CTX_HT_PTR]
    xor     eax, eax
    mov     rcx, [rsp + 8]
    add     rcx, PFX_LEN_BMASK_BYTES
    add     rcx, [rsp + 40]
    shr     rcx, 3
    rep     stosq

    mov     dword [rbx + PFX_CTX_FREE_HEAD], 0
    mov     [rbx + PFX_CTX_FREE_SLOT_CNT], r13d
    mov     dword [rbx + PFX_CTX_LRU_HEAD], PFX_INVALID_ID
    mov     dword [rbx + PFX_CTX_LRU_TAIL], PFX_INVALID_ID
    mov     dword [rbx + PFX_CTX_LEN_CNT], 0

    sub     r8, r12
    sub     r9, r12
    sub     r10, r12

    xor     ecx, ecx
    mov     rdi, [rbx + PFX_CTX_SLOTS_PTR]
.pi_sl_init:
    cmp     ecx, r13d
    jae     .pi_kv_init
    mov     dword [rdi + PFX_SL_STATE], PFX_SLOT_FREE
    mov     dword [rdi + PFX_SL_REFCNT], 0
    mov     dword [rdi + PFX_SL_LRU_PREV], PFX_INVALID_ID
    mov     dword [rdi + PFX_SL_LRU_NEXT], PFX_INVALID_ID
    mov     qword [rdi + PFX_SL_HASH], 0
    mov     dword [rdi + PFX_SL_TOK_LEN], 0
    mov     dword [rdi + PFX_SL_N_KV_BLKS], 0
    mov     dword [rdi + PFX_SL_PARENT], PFX_INVALID_ID
    mov     qword [rdi + PFX_SL_LAST_SEQ], 0
    mov     dword [rdi + PFX_SL_HIT_COUNT], 0
    mov     dword [rdi + PFX_SL_FLAGS], 0
    mov     qword [rdi + PFX_SL_NS_SALT], 0
    mov     dword [rdi + PFX_SL_ROPE_DELTA], 0
    mov     dword [rdi + PFX_SL_PAD0], 0
    mov     qword [rdi + PFX_SL_RESERVED0], 0
    lea     edx, [ecx + 1]
    cmp     edx, r13d
    jb      .pi_nf_ok
    mov     edx, PFX_INVALID_ID
.pi_nf_ok:
    mov     [rdi + PFX_SL_NEXT_FREE], edx

    mov     [rdi + PFX_SL_GDN_OFF0], r10
    mov     rax, r10
    cmp     dword [rbx + PFX_CTX_N_RANKS], 2
    jb      .pi_gdn_1r
    add     rax, [rbx + PFX_CTX_GDN_BYTES]
    mov     [rdi + PFX_SL_GDN_OFF1], rax
    add     rax, [rbx + PFX_CTX_GDN_BYTES]
    mov     r10, rax
    jmp     .pi_gdn_done
.pi_gdn_1r:
    mov     [rdi + PFX_SL_GDN_OFF1], r10
    add     r10, [rbx + PFX_CTX_GDN_BYTES]
.pi_gdn_done:
    mov     [rdi + PFX_SL_KV_TBL_OFF], r8
    mov     eax, [rbx + PFX_CTX_MAX_BLKS_SLOT]
    shl     rax, 2
    add     r8, rax

    mov     [rdi + PFX_SL_TOK_OFF], r9
    mov     eax, [rbx + PFX_CTX_MAX_TOKS_SLOT]
    shl     rax, 2
    add     r9, rax

    add     rdi, PFX_SL_SIZE
    inc     ecx
    jmp     .pi_sl_init

.pi_kv_init:
    mov     [rbx + PFX_CTX_KV_FREE_TOP], r14d
    mov     r8, [rbx + PFX_CTX_KV_REFS_PTR]
    mov     r9, [rbx + PFX_CTX_KV_FREE_PTR]
    xor     ecx, ecx
.pi_kv_lp:
    cmp     ecx, r14d
    jae     .pi_ok
    mov     dword [r8 + rcx*4], 0
    mov     eax, r14d
    dec     eax
    sub     eax, ecx
    mov     [r9 + rcx*4], eax
    inc     ecx
    jmp     .pi_kv_lp

.pi_ok:
    xor     eax, eax
    jmp     .pi_ret
.pi_inv:
    mov     rax, PFX_ERR_INVALID
    jmp     .pi_ret
.pi_oom:
    mov     rax, PFX_ERR_OOM
    jmp     .pi_ret
.pi_mmap_err:
    mov     rax, PFX_ERR_MMAP
.pi_ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void pfx_destroy(PfxCtx *ctx [rdi])
pfx_destroy:
    test    rdi, rdi
    jz      .pd_done
    push    rbx
    mov     rbx, rdi
    cmp     dword [rbx + PFX_CTX_OWNS_MMAP], 0
    je      .pd_clr
    mov     rsi, [rbx + PFX_CTX_MMAP_BYTES]
    test    rsi, rsi
    jnz     .pd_sz_ok
    mov     rsi, [rbx + PFX_CTX_ABYTES]
.pd_sz_ok:
    mov     rdi, [rbx + PFX_CTX_ARENA]
    test    rdi, rdi
    jz      .pd_clr
    mov     eax, SYS_munmap
    syscall
.pd_clr:
    cld
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, PFX_CTX_SIZE / 8
    rep     stosq
    pop     rbx
.pd_done:
    ret

; void pfx_stats(PfxCtx *ctx [rdi], PfxStats *out [rsi])
pfx_stats:
    test    rdi, rdi
    jz      .ps_done
    test    rsi, rsi
    jz      .ps_done
    mov     rax, [rdi + PFX_CTX_ABYTES]
    mov     [rsi + PFX_ST_RAM_ALLOC], rax
    mov     eax, [rdi + PFX_CTX_MAX_SLOTS]
    mov     [rsi + PFX_ST_MAX_SLOTS], eax
    mov     eax, [rdi + PFX_CTX_CACHED_CNT]
    mov     [rsi + PFX_ST_CACHED], eax
    mov     eax, [rdi + PFX_CTX_HANDLE_CNT]
    mov     [rsi + PFX_ST_HANDLES], eax
    mov     eax, [rdi + PFX_CTX_FREE_SLOT_CNT]
    mov     [rsi + PFX_ST_FREE_SLOTS], eax
    mov     eax, [rdi + PFX_CTX_MAX_KV_BLKS]
    mov     [rsi + PFX_ST_MAX_KV_BLKS], eax
    mov     eax, [rdi + PFX_CTX_KV_FREE_TOP]
    mov     [rsi + PFX_ST_FREE_KV_BLKS], eax
    mov     rax, [rdi + PFX_CTX_HITS]
    mov     [rsi + PFX_ST_HITS], rax
    mov     rax, [rdi + PFX_CTX_MISSES]
    mov     [rsi + PFX_ST_MISSES], rax
    mov     rax, [rdi + PFX_CTX_EVICTIONS]
    mov     [rsi + PFX_ST_EVICTIONS], rax
    mov     rax, [rdi + PFX_CTX_COW_SPLITS]
    mov     [rsi + PFX_ST_COW_SPLITS], rax
    mov     rax, [rdi + PFX_CTX_DMA_SAVED]
    mov     [rsi + PFX_ST_DMA_SAVED], rax
    mov     rax, [rdi + PFX_CTX_DMA_RESTORED]
    mov     [rsi + PFX_ST_DMA_RESTORED], rax
.ps_done:
    ret

; ============================================================================
; 5. Hybrid Internal Prefill Checkpoint Planner & COW Registration
; ============================================================================

; i64 pfx_plan_prefill_checkpoints(const u32 *toks [rdi], u32 tok_len [esi],
;                                  u32 stride [edx], u32 sem_tok [ecx],
;                                  u32 *out_positions [r8], u32 *out_flags [r9],
;                                  u32 max_out [[rsp+8]]) -> rax (count or <0 err)
pfx_plan_prefill_checkpoints:
    mov     r10d, [rsp + 8]
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    test    rdi, rdi
    jz      .ppc_inv
    test    r8, r8
    jz      .ppc_inv
    test    esi, esi
    jz      .ppc_zero

    test    edx, edx
    jnz     .ppc_str_ok
    mov     edx, PFX_DEFAULT_STRIDE
.ppc_str_ok:
    test    ecx, ecx
    jnz     .ppc_sem_ok
    mov     ecx, PFX_TOK_IM_END
.ppc_sem_ok:
    mov     r11d, edx
    mov     r12d, ecx
    mov     r13d, edx
    xor     r14d, r14d
    xor     ebx, ebx
.ppc_lp:
    cmp     ebx, esi
    jae     .ppc_done
    lea     r15d, [ebx + 1]
    xor     eax, eax
    cmp     [rdi + rbx*4], r12d
    jne     .ppc_chk_per
    or      eax, PFX_SLF_SEMANTIC
.ppc_chk_per:
    cmp     r15d, r13d
    jne     .ppc_chk_end
    or      eax, PFX_SLF_PERIODIC
    add     r13d, r11d
.ppc_chk_end:
    ; sglang #55555: prompt-end boundary is exempt from Delta=2048 stride
    cmp     r15d, esi
    jne     .ppc_chk_emit
    or      eax, PFX_SLF_PROMPT_END
.ppc_chk_emit:
    test    eax, eax
    jz      .ppc_next
    cmp     r14d, r10d
    jae     .ppc_done
    mov     [r8 + r14*4], r15d
    test    r9, r9
    jz      .ppc_no_flg
    mov     [r9 + r14*4], eax
.ppc_no_flg:
    inc     r14d
.ppc_next:
    inc     ebx
    jmp     .ppc_lp

.ppc_zero:
    xor     r14d, r14d
.ppc_done:
    mov     eax, r14d
    jmp     .ppc_ret
.ppc_inv:
    mov     rax, PFX_ERR_INVALID
.ppc_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; i64 pfx_insert_checkpoint(PfxCtx *ctx [rdi], const u32 *toks [rsi],
;                           u32 tok_len [edx], u32 n_kv_blocks [ecx],
;                           const u64 *kv_gpu_vas [r8]) -> slot_id (>=0) or <0 err
pfx_insert_checkpoint:
    mov     r9d, PFX_INVALID_ID
    xor     eax, eax
    jmp     _pfx_insert_checkpoint_core

; i64 pfx_insert_checkpoint_cow(PfxCtx *ctx [rdi], const u32 *toks [rsi],
;                               u32 tok_len [edx], u32 n_kv_blocks [ecx],
;                               const u64 *kv_gpu_vas [r8], u32 parent_slot_id [r9d],
;                               u32 ckpt_flags [[rsp+8]]) -> slot_id (>=0) or <0 err
pfx_insert_checkpoint_cow:
    mov     eax, [rsp + 8]

; INTERNAL: _pfx_insert_checkpoint_core(rdi..r9d, eax = ckpt_flags)
_pfx_insert_checkpoint_core:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72

    test    rdi, rdi
    jz      .pic_inv
    cmp     qword [rdi + PFX_CTX_ARENA], 0
    jz      .pic_inv
    test    rsi, rsi
    jz      .pic_inv
    test    edx, edx
    jz      .pic_inv
    cmp     edx, [rdi + PFX_CTX_MAX_TOKS_SLOT]
    ja      .pic_inv
    cmp     ecx, [rdi + PFX_CTX_MAX_BLKS_SLOT]
    ja      .pic_inv
    cmp     ecx, [rdi + PFX_CTX_MAX_KV_BLKS]
    ja      .pic_oom

    mov     rbx, rdi
    mov     [rsp + 0], rsi
    mov     [rsp + 8], edx
    mov     [rsp + 12], ecx
    mov     [rsp + 16], r8
    mov     dword [rsp + 32], 0
    mov     [rsp + 36], eax
    mov     qword [rsp + 40], 0
    mov     dword [rsp + 48], 0
    mov     [rsp + 52], r9d
    mov     dword [rsp + 56], 0

    mov     eax, edx
    xor     edx, edx
    div     dword [rbx + PFX_CTX_BLK_TOKS]
    test    edx, edx
    jnz     .pic_chk_parent
    or      dword [rsp + 36], PFX_SLF_ALIGNED

.pic_chk_parent:
    mov     esi, [rsp + 52]
    cmp     esi, PFX_INVALID_ID
    je      .pic_do_hash
    cmp     esi, [rbx + PFX_CTX_MAX_SLOTS]
    jae     .pic_do_hash
    mov     rdi, rbx
    call    _pfx_slot_ptr
    mov     r14, rax
    cmp     dword [r14 + PFX_SL_STATE], PFX_SLOT_FREE
    je      .pic_do_hash
    mov     rcx, [r14 + PFX_SL_NS_SALT]
    cmp     rcx, [rbx + PFX_CTX_NS_SALT]
    jne     .pic_do_hash
    mov     ecx, [r14 + PFX_SL_TOK_LEN]
    test    ecx, ecx
    jz      .pic_do_hash
    cmp     ecx, [rsp + 8]
    jae     .pic_do_hash

    mov     rdi, [rbx + PFX_CTX_ARENA]
    add     rdi, [r14 + PFX_SL_TOK_OFF]
    mov     rsi, [rsp + 0]
    call    _pfx_tok_eq
    test    eax, eax
    jz      .pic_do_hash

    mov     eax, [r14 + PFX_SL_TOK_LEN]
    xor     edx, edx
    div     dword [rbx + PFX_CTX_BLK_TOKS]
    mov     ecx, [r14 + PFX_SL_N_KV_BLKS]
    cmp     eax, ecx
    cmova   eax, ecx
    mov     ecx, [rsp + 12]
    cmp     eax, ecx
    cmova   eax, ecx
    test    eax, eax
    jz      .pic_do_hash
    mov     [rsp + 40], r14
    mov     [rsp + 48], eax
    inc     dword [r14 + PFX_SL_REFCNT]

.pic_do_hash:
    mov     rdi, [rsp + 0]
    mov     esi, [rsp + 8]
    mov     rdx, [rbx + PFX_CTX_NS_SALT]
    call    pfx_hash_tokens_salted
    mov     [rsp + 24], rax

    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, [rsp + 0]
    mov     ecx, [rsp + 8]
    call    _pfx_ht_find
    cmp     eax, PFX_INVALID_ID
    je      .pic_new_slot

    mov     r12d, eax
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_slot_ptr
    mov     r13, rax
    cmp     dword [r13 + PFX_SL_REFCNT], 0
    jne     .pic_dma_unpin
    test    dword [r13 + PFX_SL_FLAGS], PFX_SLF_DMA_INFLIGHT
    jnz     .pic_dma_unpin
    mov     dword [rsp + 32], 1
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_unlink
    mov     ecx, [r13 + PFX_SL_TOK_LEN]
    mov     [rsp + 56], ecx
    mov     rdi, rbx
    mov     rsi, r13
    call    _pfx_release_slot_kv

    mov     esi, [rsp + 12]
    sub     esi, [rsp + 48]
    mov     rdi, rbx
    call    _pfx_ensure_kv_blocks
    test    eax, eax
    jns     .pic_fill_slot
    mov     rdi, rbx
    mov     rsi, [rsp + 24]
    mov     edx, r12d
    call    _pfx_ht_remove
    mov     rdi, rbx
    mov     esi, [rsp + 56]
    call    _pfx_len_del
    dec     dword [rbx + PFX_CTX_CACHED_CNT]
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_free_slot_push
    jmp     .pic_oom_unpin

.pic_new_slot:
    mov     esi, [rsp + 12]
    sub     esi, [rsp + 48]
    mov     rdi, rbx
    call    _pfx_ensure_kv_blocks
    test    eax, eax
    js      .pic_oom_unpin

    mov     rdi, rbx
    call    _pfx_alloc_slot
    cmp     eax, PFX_INVALID_ID
    je      .pic_oom_unpin
    mov     r12d, eax
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_slot_ptr
    mov     r13, rax

.pic_fill_slot:
    mov     rdi, rbx
    mov     rsi, [rbx + PFX_CTX_ARENA]
    add     rsi, [r13 + PFX_SL_TOK_OFF]
    mov     rdx, [rsp + 0]
    mov     ecx, [rsp + 8]
    shl     rcx, 2
    call    _pfx_copy_bulk

    xor     r14d, r14d
.pic_gdn_lp:
    cmp     r14d, [rbx + PFX_CTX_N_RANKS]
    jae     .pic_kv_alloc
    mov     rdx, [rbx + PFX_CTX_ARENA]
    mov     rcx, [rbx + PFX_CTX_DMA + PFX_DMA_GDN_GPU0]
    test    r14d, r14d
    jz      .pic_gdn_r0
    add     rdx, [r13 + PFX_SL_GDN_OFF1]
    mov     rcx, [rbx + PFX_CTX_DMA + PFX_DMA_GDN_GPU1]
    jmp     .pic_gdn_go
.pic_gdn_r0:
    add     rdx, [r13 + PFX_SL_GDN_OFF0]
.pic_gdn_go:
    mov     rdi, rbx
    mov     esi, r14d
    mov     r8, [rbx + PFX_CTX_GDN_RAW_BYTES]
    xor     r9d, r9d
    call    _pfx_dma_xfer_rank
    inc     r14d
    jmp     .pic_gdn_lp

.pic_kv_alloc:
    mov     ebp, [rsp + 12]
    mov     [r13 + PFX_SL_N_KV_BLKS], ebp
    test    ebp, ebp
    jz      .pic_commit

    mov     r15, [rbx + PFX_CTX_ARENA]
    add     r15, [r13 + PFX_SL_KV_TBL_OFF]

    xor     r14d, r14d
    mov     eax, [rsp + 48]
    test    eax, eax
    jz      .pic_kv_lp
    mov     rsi, [rsp + 40]
    mov     rdi, [rbx + PFX_CTX_ARENA]
    add     rdi, [rsi + PFX_SL_KV_TBL_OFF]
    mov     r8, [rbx + PFX_CTX_KV_REFS_PTR]
.pic_cow_share_lp:
    cmp     r14d, eax
    jae     .pic_cow_share_done
    mov     edx, [rdi + r14*4]
    mov     [r15 + r14*4], edx
    inc     dword [r8 + rdx*4]
    inc     r14d
    jmp     .pic_cow_share_lp
.pic_cow_share_done:
    add     [rbx + PFX_CTX_COW_SAVED_BLKS], rax

.pic_kv_lp:
    cmp     r14d, ebp
    jae     .pic_commit
    mov     rdi, rbx
    call    _pfx_kv_alloc_blk
    cmp     eax, PFX_INVALID_ID
    je      .pic_rollback_oom
    mov     [r15 + r14*4], eax

    mov     rcx, [rsp + 16]
    test    rcx, rcx
    jz      .pic_kv_next

    push    rax
    xor     ecx, ecx
.pic_kvr_lp:
    cmp     ecx, [rbx + PFX_CTX_N_RANKS]
    jae     .pic_kvr_done
    push    rcx
    mov     rdi, rbx
    mov     esi, [rsp + 8]
    mov     edx, ecx
    call    _pfx_kv_block_ptr
    mov     rdx, rax
    mov     rcx, [rsp + 0]
    mov     rsi, [rsp + 16 + 16]
    mov     rsi, [rsi + rcx*8]
    test    rsi, rsi
    jz      .pic_kvr_skip
    mov     rax, r14
    imul    rax, [rbx + PFX_CTX_KV_RAW_BYTES]
    add     rsi, rax
    mov     rdi, rbx
    mov     rcx, rsi
    mov     esi, [rsp + 0]
    mov     r8, [rbx + PFX_CTX_KV_RAW_BYTES]
    xor     r9d, r9d
    call    _pfx_dma_xfer_rank
.pic_kvr_skip:
    pop     rcx
    inc     ecx
    jmp     .pic_kvr_lp
.pic_kvr_done:
    pop     rax
.pic_kv_next:
    inc     r14d
    jmp     .pic_kv_lp

.pic_commit:
    mov     rax, [rsp + 40]
    test    rax, rax
    jz      .pic_no_p_unpin
    dec     dword [rax + PFX_SL_REFCNT]
.pic_no_p_unpin:

    mov     dword [r13 + PFX_SL_STATE], PFX_SLOT_CACHED
    mov     dword [r13 + PFX_SL_REFCNT], 0
    mov     rax, [rsp + 24]
    mov     [r13 + PFX_SL_HASH], rax
    mov     ecx, [rsp + 8]
    mov     [r13 + PFX_SL_TOK_LEN], ecx
    mov     eax, [rsp + 52]
    mov     [r13 + PFX_SL_PARENT], eax
    mov     eax, [rsp + 36]
    mov     [r13 + PFX_SL_FLAGS], eax
    mov     rax, [rbx + PFX_CTX_NS_SALT]
    mov     [r13 + PFX_SL_NS_SALT], rax
    mov     eax, [rbx + PFX_CTX_CUR_ROPE_DELTA]
    mov     [r13 + PFX_SL_ROPE_DELTA], eax
    cmp     dword [rsp + 32], 0
    jne     .pic_lru_add

    mov     dword [r13 + PFX_SL_HIT_COUNT], 0
    mov     rdi, rbx
    mov     rsi, [rsp + 24]
    mov     edx, r12d
    mov     ecx, [rsp + 8]
    call    _pfx_ht_insert
    mov     rdi, rbx
    mov     esi, [rsp + 8]
    call    _pfx_len_add
    inc     dword [rbx + PFX_CTX_CACHED_CNT]

.pic_lru_add:
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_push_head
    mov     eax, r12d
    jmp     .pic_ret

.pic_rollback_oom:
    mov     [r13 + PFX_SL_N_KV_BLKS], r14d
    mov     rdi, rbx
    mov     rsi, r13
    call    _pfx_release_slot_kv
    cmp     dword [rsp + 32], 0
    je      .pic_rb_free
    mov     rdi, rbx
    mov     rsi, [rsp + 24]
    mov     edx, r12d
    call    _pfx_ht_remove
    mov     rdi, rbx
    mov     esi, [rsp + 56]
    call    _pfx_len_del
    dec     dword [rbx + PFX_CTX_CACHED_CNT]
.pic_rb_free:
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_free_slot_push
.pic_dma_unpin:
    mov     rax, [rsp + 40]
    test    rax, rax
    jz      .pic_dma_err
    dec     dword [rax + PFX_SL_REFCNT]
.pic_dma_err:
    mov     rax, PFX_ERR_DMA
    jmp     .pic_ret
.pic_oom_unpin:
    mov     rax, [rsp + 40]
    test    rax, rax
    jz      .pic_oom
    dec     dword [rax + PFX_SL_REFCNT]
.pic_oom:
    mov     rax, PFX_ERR_OOM
    jmp     .pic_ret
.pic_inv:
    mov     rax, PFX_ERR_INVALID
.pic_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 6. Fast Prefix Lookups: Exact, Length-Directory Longest, < 1 us Bitmask Scan
; ============================================================================

; i64 pfx_lookup_exact(PfxCtx *ctx [rdi], const u32 *toks [rsi], u32 tok_len [edx])
pfx_lookup_exact:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    test    rdi, rdi
    jz      .ple_miss_noinc
    mov     rbx, rdi
    cmp     qword [rbx + PFX_CTX_ARENA], 0
    jz      .ple_miss_noinc
    test    rsi, rsi
    jz      .ple_miss
    test    edx, edx
    jz      .ple_miss
    cmp     dword [rbx + PFX_CTX_CACHED_CNT], 0
    je      .ple_miss
    mov     r12, rsi
    mov     r13d, edx
    mov     rdi, r12
    mov     esi, r13d
    mov     rdx, [rbx + PFX_CTX_NS_SALT]
    call    pfx_hash_tokens_salted
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, r13d
    call    _pfx_ht_find
    cmp     eax, PFX_INVALID_ID
    je      .ple_miss
    mov     r14d, eax
    mov     rdi, rbx
    mov     esi, r14d
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_HIT_COUNT], 0xFFFFFFFF
    je      .ple_lru
    inc     dword [rax + PFX_SL_HIT_COUNT]
.ple_lru:
    mov     rdi, rbx
    mov     esi, r14d
    call    _pfx_lru_unlink
    mov     rdi, rbx
    mov     esi, r14d
    call    _pfx_lru_push_head
    inc     qword [rbx + PFX_CTX_HITS]
    mov     eax, r14d
    jmp     .ple_ret
.ple_miss:
    inc     qword [rbx + PFX_CTX_MISSES]
.ple_miss_noinc:
    mov     rax, PFX_ERR_NOTFOUND
.ple_ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; i64 pfx_lookup_longest(PfxCtx *ctx [rdi], const u32 *toks [rsi],
;                        u32 tok_len [edx], u32 *out_matched_len [rcx]) -> slot_id or NOTFOUND
pfx_lookup_longest:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0], rcx
    test    rcx, rcx
    jz      .pl_no_zero
    mov     dword [rcx], 0
.pl_no_zero:
    test    rdi, rdi
    jz      .pl_miss_noinc
    mov     rbx, rdi
    cmp     qword [rbx + PFX_CTX_ARENA], 0
    jz      .pl_miss_noinc
    test    rsi, rsi
    jz      .pl_miss
    test    edx, edx
    jz      .pl_miss
    cmp     dword [rbx + PFX_CTX_CACHED_CNT], 0
    je      .pl_miss
    mov     ecx, [rbx + PFX_CTX_LEN_CNT]
    test    ecx, ecx
    jz      .pl_miss

    mov     r8, [rbx + PFX_CTX_LEN_TBL_PTR]
    mov     [rsp + 16], r8

    xor     eax, eax
    mov     r9d, ecx
.pl_ub:
    cmp     eax, r9d
    jae     .pl_ub_done
    lea     r10d, [eax + r9d]
    shr     r10d, 1
    cmp     [r8 + r10*8 + PFX_LE_LEN], edx
    ja      .pl_ub_lo
    lea     eax, [r10d + 1]
    jmp     .pl_ub
.pl_ub_lo:
    mov     r9d, r10d
    jmp     .pl_ub
.pl_ub_done:
    test    eax, eax
    jz      .pl_miss
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 8], PFX_INVALID_ID
    mov     dword [rsp + 12], 0

    mov     r12, rsi
    mov     r14, PFX_FNV_OFFSET
    xor     r14, [rbx + PFX_CTX_NS_SALT]
    xor     r15d, r15d

.pl_cand_lp:
    mov     ecx, [rsp + 28]
    cmp     ecx, [rsp + 24]
    jae     .pl_done_scan
    mov     r8, [rsp + 16]
    mov     ebp, [r8 + rcx*8 + PFX_LE_LEN]
    mov     r9, PFX_FNV_PRIME

.pl_fnv_lp:
    cmp     r15d, ebp
    jae     .pl_probe
    mov     eax, [r12 + r15*4]
    xor     r14, rax
    imul    r14, r9
    inc     r15d
    jmp     .pl_fnv_lp

.pl_probe:
    mov     rdi, r14
    mov     esi, ebp
    call    pfx_hash_finalize
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, ebp
    call    _pfx_ht_find
    cmp     eax, PFX_INVALID_ID
    je      .pl_cand_next
    mov     [rsp + 8], eax
    mov     [rsp + 12], ebp
.pl_cand_next:
    inc     dword [rsp + 28]
    jmp     .pl_cand_lp

.pl_done_scan:
    mov     r12d, [rsp + 8]
    cmp     r12d, PFX_INVALID_ID
    je      .pl_miss

    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_HIT_COUNT], 0xFFFFFFFF
    je      .pl_lru
    inc     dword [rax + PFX_SL_HIT_COUNT]
.pl_lru:
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_unlink
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_push_head
    inc     qword [rbx + PFX_CTX_HITS]

    mov     rcx, [rsp + 0]
    test    rcx, rcx
    jz      .pl_ret_hit
    mov     eax, [rsp + 12]
    mov     [rcx], eax
.pl_ret_hit:
    mov     eax, r12d
    jmp     .pl_ret

.pl_miss:
    inc     qword [rbx + PFX_CTX_MISSES]
.pl_miss_noinc:
    mov     rax, PFX_ERR_NOTFOUND
.pl_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; u32 pfx_peek_longest_len(const PfxCtx *ctx [rdi], const u32 *toks [rsi],
;                          u32 tok_len [edx]) -> eax (longest cached len <= tok_len, 0 on miss)
; Strictly read-only: does NOT mutate LRU order, hit/miss stats, or slot hit_count.
pfx_peek_longest_len:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; 6 pushes + ret + 40 = 96B (16B aligned!)

    test    rdi, rdi
    jz      .ppk_zero
    mov     rbx, rdi
    cmp     qword [rbx + PFX_CTX_ARENA], 0
    jz      .ppk_zero
    test    rsi, rsi
    jz      .ppk_zero
    test    edx, edx
    jz      .ppk_zero
    cmp     dword [rbx + PFX_CTX_CACHED_CNT], 0
    je      .ppk_zero
    mov     ecx, [rbx + PFX_CTX_LEN_CNT]
    test    ecx, ecx
    jz      .ppk_zero

    mov     r8, [rbx + PFX_CTX_LEN_TBL_PTR]
    mov     [rsp + 16], r8

    xor     eax, eax
    mov     r9d, ecx
.ppk_ub:
    cmp     eax, r9d
    jae     .ppk_ub_done
    lea     r10d, [eax + r9d]
    shr     r10d, 1
    cmp     [r8 + r10*8 + PFX_LE_LEN], edx
    ja      .ppk_ub_lo
    lea     eax, [r10d + 1]
    jmp     .ppk_ub
.ppk_ub_lo:
    mov     r9d, r10d
    jmp     .ppk_ub
.ppk_ub_done:
    test    eax, eax
    jz      .ppk_zero
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0
    mov     dword [rsp + 12], 0

    mov     r12, rsi
    mov     r14, PFX_FNV_OFFSET
    xor     r14, [rbx + PFX_CTX_NS_SALT]
    xor     r15d, r15d

.ppk_cand_lp:
    mov     ecx, [rsp + 28]
    cmp     ecx, [rsp + 24]
    jae     .ppk_done
    mov     r8, [rsp + 16]
    mov     ebp, [r8 + rcx*8 + PFX_LE_LEN]
    mov     r9, PFX_FNV_PRIME
.ppk_fnv_lp:
    cmp     r15d, ebp
    jae     .ppk_probe
    mov     eax, [r12 + r15*4]
    xor     r14, rax
    imul    r14, r9
    inc     r15d
    jmp     .ppk_fnv_lp
.ppk_probe:
    mov     rdi, r14
    mov     esi, ebp
    call    pfx_hash_finalize
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, ebp
    call    _pfx_ht_find
    cmp     eax, PFX_INVALID_ID
    je      .ppk_cand_next
    mov     [rsp + 12], ebp
.ppk_cand_next:
    inc     dword [rsp + 28]
    jmp     .ppk_cand_lp
.ppk_done:
    mov     eax, [rsp + 12]
    jmp     .ppk_ret
.ppk_zero:
    xor     eax, eax
.ppk_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; i64 pfx_lookup_aligned_bmask(PfxCtx *ctx [rdi], const u32 *toks [rsi],
;                              u32 tok_len [edx], const u64 *blk_fnv [rcx],
;                              u32 *out_matched_len [r8]) -> slot_id or NOTFOUND
pfx_lookup_aligned_bmask:
    test    rcx, rcx
    jnz     .pab_fast
    mov     rcx, r8
    jmp     pfx_lookup_longest

.pab_fast:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     [rsp + 0], r8
    test    r8, r8
    jz      .pab_no_z
    mov     dword [r8], 0
.pab_no_z:
    test    rdi, rdi
    jz      .pab_miss_noinc
    mov     rbx, rdi
    cmp     qword [rbx + PFX_CTX_ARENA], 0
    jz      .pab_miss_noinc
    test    rsi, rsi
    jz      .pab_miss
    test    edx, edx
    jz      .pab_miss
    cmp     dword [rbx + PFX_CTX_CACHED_CNT], 0
    je      .pab_miss

    mov     r12, rsi
    mov     [rsp + 8], rcx

    mov     eax, edx
    xor     edx, edx
    div     dword [rbx + PFX_CTX_BLK_TOKS]
    test    eax, eax
    jz      .pab_miss
    cmp     eax, PFX_LEN_BMASK_WORDS * 64
    jbe     .pab_mb_ok
    mov     eax, PFX_LEN_BMASK_WORDS * 64
.pab_mb_ok:
    mov     [rsp + 16], eax

    dec     eax
    mov     r13d, eax
    shr     r13d, 6
    mov     ecx, eax
    and     ecx, 63
    mov     r15, [rbx + PFX_CTX_LEN_BMASK_PTR]
    mov     r14, [r15 + r13*8]
    mov     eax, 63
    sub     eax, ecx
    mov     ecx, eax
    mov     rax, -1
    shr     rax, cl
    and     r14, rax

.pab_word_lp:
    test    r14, r14
    jnz     .pab_bit_lp
    dec     r13d
    js      .pab_miss
    mov     r14, [r15 + r13*8]
    jmp     .pab_word_lp

.pab_bit_lp:
    bsr     rbp, r14
    mov     ecx, ebp
    mov     rax, 1
    shl     rax, cl
    xor     r14, rax

    mov     eax, r13d
    shl     eax, 6
    or      eax, ebp
    mov     rcx, [rsp + 8]
    mov     rdi, [rcx + rax*8]
    inc     eax
    imul    eax, [rbx + PFX_CTX_BLK_TOKS]
    mov     ebp, eax
    mov     esi, ebp
    call    pfx_hash_finalize
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, ebp
    call    _pfx_ht_find
    cmp     eax, PFX_INVALID_ID
    je      .pab_word_lp

    mov     r12d, eax
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_HIT_COUNT], 0xFFFFFFFF
    je      .pab_lru
    inc     dword [rax + PFX_SL_HIT_COUNT]
.pab_lru:
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_unlink
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_push_head
    inc     qword [rbx + PFX_CTX_HITS]

    mov     rcx, [rsp + 0]
    test    rcx, rcx
    jz      .pab_ret_hit
    mov     [rcx], ebp
.pab_ret_hit:
    mov     eax, r12d
    jmp     .pab_ret

.pab_miss:
    inc     qword [rbx + PFX_CTX_MISSES]
.pab_miss_noinc:
    mov     rax, PFX_ERR_NOTFOUND
.pab_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 7. Restore Checkpoint & Q29 Trajectory State-Handle API
; ============================================================================

; INTERNAL: _pfx_restore_slot_common(ctx [rdi], slot_id [esi], kv_gpu_vas [rdx], req_state [ecx]) -> i64
_pfx_restore_slot_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    test    rdi, rdi
    jz      .prs_inv
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .prs_inv

    mov     rbx, rdi
    mov     r12d, esi
    mov     [rsp + 0], rdx
    mov     r14d, ecx

    call    _pfx_slot_ptr
    mov     r13, rax
    mov     eax, [r13 + PFX_SL_STATE]
    cmp     eax, PFX_SLOT_FREE
    je      .prs_inv
    test    r14d, r14d
    jz      .prs_st_ok
    cmp     eax, r14d
    jne     .prs_inv
.prs_st_ok:
    cmp     dword [r13 + PFX_SL_STATE], PFX_SLOT_CACHED
    jne     .prs_gdn
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_unlink
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_push_head

.prs_gdn:
    xor     r14d, r14d
.prs_gdn_lp:
    cmp     r14d, [rbx + PFX_CTX_N_RANKS]
    jae     .prs_kv
    mov     rdx, [rbx + PFX_CTX_ARENA]
    mov     rcx, [rbx + PFX_CTX_DMA + PFX_DMA_GDN_GPU0]
    test    r14d, r14d
    jz      .prs_gdn_r0
    add     rdx, [r13 + PFX_SL_GDN_OFF1]
    mov     rcx, [rbx + PFX_CTX_DMA + PFX_DMA_GDN_GPU1]
    jmp     .prs_gdn_go
.prs_gdn_r0:
    add     rdx, [r13 + PFX_SL_GDN_OFF0]
.prs_gdn_go:
    mov     rdi, rbx
    mov     esi, r14d
    mov     r8, [rbx + PFX_CTX_GDN_RAW_BYTES]
    mov     r9d, 1
    call    _pfx_dma_xfer_rank
    inc     r14d
    jmp     .prs_gdn_lp

.prs_kv:
    mov     rax, [rsp + 0]
    test    rax, rax
    jz      .prs_ok
    mov     ebp, [r13 + PFX_SL_N_KV_BLKS]
    test    ebp, ebp
    jz      .prs_ok
    mov     r15, [rbx + PFX_CTX_ARENA]
    add     r15, [r13 + PFX_SL_KV_TBL_OFF]
    xor     r14d, r14d
.prs_kv_lp:
    cmp     r14d, ebp
    jae     .prs_ok
    mov     eax, [r15 + r14*4]
    push    rax
    xor     ecx, ecx
.prs_kvr_lp:
    cmp     ecx, [rbx + PFX_CTX_N_RANKS]
    jae     .prs_kvr_done
    push    rcx
    mov     rdi, rbx
    mov     esi, [rsp + 8]
    mov     edx, ecx
    call    _pfx_kv_block_ptr
    mov     rdx, rax
    mov     rcx, [rsp + 0]
    mov     rsi, [rsp + 16 + 0]
    mov     rsi, [rsi + rcx*8]
    test    rsi, rsi
    jz      .prs_kvr_skip
    mov     rax, r14
    imul    rax, [rbx + PFX_CTX_KV_RAW_BYTES]
    add     rsi, rax
    mov     rdi, rbx
    mov     rcx, rsi
    mov     esi, [rsp + 0]
    mov     r8, [rbx + PFX_CTX_KV_RAW_BYTES]
    mov     r9d, 1
    call    _pfx_dma_xfer_rank
.prs_kvr_skip:
    pop     rcx
    inc     ecx
    jmp     .prs_kvr_lp
.prs_kvr_done:
    pop     rax
    inc     r14d
    jmp     .prs_kv_lp

.prs_ok:
    xor     eax, eax
    jmp     .prs_ret
.prs_inv:
    mov     rax, PFX_ERR_INVALID
.prs_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; i64 pfx_restore_checkpoint(PfxCtx *ctx [rdi], u32 slot_id [esi], const u64 *kv_gpu_vas [rdx])
pfx_restore_checkpoint:
    xor     ecx, ecx
    jmp     _pfx_restore_slot_common

; i64 pfx_fork_handle(PfxCtx *ctx [rdi], u32 src_slot_or_handle [esi]) -> handle_id or <0 err
pfx_clone_handle:
pfx_fork_handle:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    test    rdi, rdi
    jz      .pfh_inv
    cmp     qword [rdi + PFX_CTX_ARENA], 0
    jz      .pfh_inv
    mov     rbx, rdi
    mov     r12d, esi

    xor     r13, r13
    cmp     r12d, PFX_INVALID_ID
    je      .pfh_alloc
    cmp     r12d, [rbx + PFX_CTX_MAX_SLOTS]
    jae     .pfh_inv
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_slot_ptr
    mov     r13, rax
    cmp     dword [r13 + PFX_SL_STATE], PFX_SLOT_FREE
    je      .pfh_inv

    inc     dword [r13 + PFX_SL_REFCNT]

.pfh_alloc:
    mov     rdi, rbx
    call    _pfx_alloc_slot
    test    r13, r13
    jz      .pfh_no_unpin
    dec     dword [r13 + PFX_SL_REFCNT]
.pfh_no_unpin:
    cmp     eax, PFX_INVALID_ID
    je      .pfh_oom

    mov     r14d, eax
    mov     rdi, rbx
    mov     esi, r14d
    call    _pfx_slot_ptr
    mov     r15, rax

    mov     dword [r15 + PFX_SL_STATE], PFX_SLOT_HANDLE
    mov     dword [r15 + PFX_SL_REFCNT], 1
    mov     dword [r15 + PFX_SL_LRU_PREV], PFX_INVALID_ID
    mov     dword [r15 + PFX_SL_LRU_NEXT], PFX_INVALID_ID
    mov     qword [r15 + PFX_SL_HASH], 0
    mov     [r15 + PFX_SL_PARENT], r12d
    mov     dword [r15 + PFX_SL_HIT_COUNT], 0
    mov     dword [r15 + PFX_SL_FLAGS], 0
    mov     rax, [rbx + PFX_CTX_NS_SALT]
    mov     [r15 + PFX_SL_NS_SALT], rax
    mov     dword [r15 + PFX_SL_ROPE_DELTA], 0
    inc     dword [rbx + PFX_CTX_HANDLE_CNT]

    test    r13, r13
    jz      .pfh_empty_init

    mov     rax, [r13 + PFX_SL_NS_SALT]
    mov     [r15 + PFX_SL_NS_SALT], rax
    mov     eax, [r13 + PFX_SL_ROPE_DELTA]
    mov     [r15 + PFX_SL_ROPE_DELTA], eax

    mov     rdi, rbx
    mov     rsi, [rbx + PFX_CTX_ARENA]
    add     rsi, [r15 + PFX_SL_GDN_OFF0]
    mov     rdx, [rbx + PFX_CTX_ARENA]
    add     rdx, [r13 + PFX_SL_GDN_OFF0]
    mov     rcx, [rbx + PFX_CTX_GDN_RAW_BYTES]
    call    _pfx_copy_bulk

    cmp     dword [rbx + PFX_CTX_N_RANKS], 2
    jb      .pfh_copy_kv
    mov     rdi, rbx
    mov     rsi, [rbx + PFX_CTX_ARENA]
    add     rsi, [r15 + PFX_SL_GDN_OFF1]
    mov     rdx, [rbx + PFX_CTX_ARENA]
    add     rdx, [r13 + PFX_SL_GDN_OFF1]
    mov     rcx, [rbx + PFX_CTX_GDN_RAW_BYTES]
    call    _pfx_copy_bulk

.pfh_copy_kv:
    mov     eax, [r13 + PFX_SL_TOK_LEN]
    mov     [r15 + PFX_SL_TOK_LEN], eax
    test    eax, eax
    jz      .pfh_kv_tbl
    mov     rdi, rbx
    mov     rsi, [rbx + PFX_CTX_ARENA]
    add     rsi, [r15 + PFX_SL_TOK_OFF]
    mov     rdx, [rbx + PFX_CTX_ARENA]
    add     rdx, [r13 + PFX_SL_TOK_OFF]
    mov     ecx, eax
    shl     rcx, 2
    call    _pfx_copy_bulk

.pfh_kv_tbl:
    mov     ebp, [r13 + PFX_SL_N_KV_BLKS]
    mov     [r15 + PFX_SL_N_KV_BLKS], ebp
    test    ebp, ebp
    jz      .pfh_ok
    mov     rdi, [rbx + PFX_CTX_ARENA]
    add     rdi, [r15 + PFX_SL_KV_TBL_OFF]
    mov     rsi, [rbx + PFX_CTX_ARENA]
    add     rsi, [r13 + PFX_SL_KV_TBL_OFF]
    mov     r8, [rbx + PFX_CTX_KV_REFS_PTR]
    xor     ecx, ecx
.pfh_cow_lp:
    cmp     ecx, ebp
    jae     .pfh_ok
    mov     eax, [rsi + rcx*4]
    mov     [rdi + rcx*4], eax
    inc     dword [r8 + rax*4]
    inc     ecx
    jmp     .pfh_cow_lp

.pfh_empty_init:
    mov     dword [r15 + PFX_SL_TOK_LEN], 0
    mov     dword [r15 + PFX_SL_N_KV_BLKS], 0
    cld
    mov     rdi, [rbx + PFX_CTX_ARENA]
    add     rdi, [r15 + PFX_SL_GDN_OFF0]
    xor     eax, eax
    mov     rcx, [rbx + PFX_CTX_GDN_BYTES]
    cmp     dword [rbx + PFX_CTX_N_RANKS], 2
    jb      .pfh_z1
    shl     rcx, 1
.pfh_z1:
    shr     rcx, 3
    rep     stosq

.pfh_ok:
    mov     eax, r14d
    jmp     .pfh_ret
.pfh_oom:
    mov     rax, PFX_ERR_OOM
    jmp     .pfh_ret
.pfh_inv:
    mov     rax, PFX_ERR_INVALID
.pfh_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; i64 pfx_restore_handle(PfxCtx *ctx [rdi], u32 handle_id [esi], const u64 *kv_gpu_vas [rdx])
pfx_restore_handle:
    mov     ecx, PFX_SLOT_HANDLE
    jmp     _pfx_restore_slot_common

; i64 pfx_kill_handle(PfxCtx *ctx [rdi], u32 handle_id [esi]) -> 0 ok, <0 invalid
pfx_kill_handle:
    push    rbx
    push    r12
    push    r13
    test    rdi, rdi
    jz      .pkh_inv
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .pkh_inv
    mov     rbx, rdi
    mov     r12d, esi
    call    _pfx_slot_ptr
    mov     r13, rax
    cmp     dword [r13 + PFX_SL_STATE], PFX_SLOT_HANDLE
    jne     .pkh_inv
    test    dword [r13 + PFX_SL_FLAGS], PFX_SLF_DMA_INFLIGHT
    jnz     .pkh_dma

    mov     rdi, rbx
    mov     rsi, r13
    call    _pfx_release_slot_kv

    dec     dword [rbx + PFX_CTX_HANDLE_CNT]
    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_free_slot_push
    xor     eax, eax
    jmp     .pkh_ret
.pkh_dma:
    mov     rax, PFX_ERR_DMA
    jmp     .pkh_ret
.pkh_inv:
    mov     rax, PFX_ERR_INVALID
.pkh_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; i64 pfx_publish_handle(PfxCtx *ctx [rdi], u32 handle_id [esi],
;                        const u32 *toks [rdx], u32 tok_len [ecx]) -> slot_id or <0 err
pfx_publish_handle:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16

    test    rdi, rdi
    jz      .pph_inv
    test    rdx, rdx
    jz      .pph_inv
    test    ecx, ecx
    jz      .pph_inv
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .pph_inv
    cmp     ecx, [rdi + PFX_CTX_MAX_TOKS_SLOT]
    ja      .pph_inv

    mov     rbx, rdi
    mov     r12d, esi
    mov     [rsp + 0], rdx
    mov     [rsp + 8], ecx

    call    _pfx_slot_ptr
    mov     r13, rax
    cmp     dword [r13 + PFX_SL_STATE], PFX_SLOT_HANDLE
    jne     .pph_inv
    test    dword [r13 + PFX_SL_FLAGS], PFX_SLF_DMA_INFLIGHT
    jnz     .pph_dma

    mov     rdi, [rsp + 0]
    mov     esi, [rsp + 8]
    mov     rdx, [rbx + PFX_CTX_NS_SALT]
    call    pfx_hash_tokens_salted
    mov     r14, rax

    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, [rsp + 0]
    mov     ecx, [rsp + 8]
    call    _pfx_ht_find
    cmp     eax, PFX_INVALID_ID
    je      .pph_no_dup
    mov     ebp, eax
    mov     rdi, rbx
    mov     esi, ebp
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_REFCNT], 0
    jne     .pph_dma
    test    dword [rax + PFX_SL_FLAGS], PFX_SLF_DMA_INFLIGHT
    jnz     .pph_dma
    push    rax
    mov     rdi, rbx
    mov     esi, ebp
    call    _pfx_lru_unlink
    mov     rdi, rbx
    mov     rsi, r14
    mov     edx, ebp
    call    _pfx_ht_remove
    pop     rax
    push    rax
    mov     rdi, rbx
    mov     esi, [rax + PFX_SL_TOK_LEN]
    call    _pfx_len_del
    pop     rsi
    mov     rdi, rbx
    call    _pfx_release_slot_kv
    dec     dword [rbx + PFX_CTX_CACHED_CNT]
    mov     rdi, rbx
    mov     esi, ebp
    call    _pfx_free_slot_push

.pph_no_dup:
    mov     rdi, rbx
    mov     rsi, [rbx + PFX_CTX_ARENA]
    add     rsi, [r13 + PFX_SL_TOK_OFF]
    mov     rdx, [rsp + 0]
    mov     ecx, [rsp + 8]
    shl     rcx, 2
    call    _pfx_copy_bulk

    mov     dword [r13 + PFX_SL_STATE], PFX_SLOT_CACHED
    mov     dword [r13 + PFX_SL_REFCNT], 0
    mov     [r13 + PFX_SL_HASH], r14
    mov     rax, [rbx + PFX_CTX_NS_SALT]
    mov     [r13 + PFX_SL_NS_SALT], rax
    mov     ecx, [rsp + 8]
    mov     [r13 + PFX_SL_TOK_LEN], ecx
    mov     dword [r13 + PFX_SL_HIT_COUNT], 0
    mov     dword [r13 + PFX_SL_FLAGS], 0
    mov     eax, ecx
    xor     edx, edx
    div     dword [rbx + PFX_CTX_BLK_TOKS]
    test    edx, edx
    jnz     .pph_al_done
    mov     dword [r13 + PFX_SL_FLAGS], PFX_SLF_ALIGNED
.pph_al_done:
    dec     dword [rbx + PFX_CTX_HANDLE_CNT]
    inc     dword [rbx + PFX_CTX_CACHED_CNT]

    mov     rdi, rbx
    mov     rsi, r14
    mov     edx, r12d
    mov     ecx, [rsp + 8]
    call    _pfx_ht_insert

    mov     rdi, rbx
    mov     esi, [rsp + 8]
    call    _pfx_len_add

    mov     rdi, rbx
    mov     esi, r12d
    call    _pfx_lru_push_head
    mov     eax, r12d
    jmp     .pph_ret
.pph_dma:
    mov     rax, PFX_ERR_DMA
    jmp     .pph_ret
.pph_inv:
    mov     rax, PFX_ERR_INVALID
.pph_ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void *pfx_handle_gdn_ptr(PfxCtx *ctx [rdi], u32 slot_or_handle [esi], u32 rank [edx]) -> rax or NULL
pfx_handle_gdn_ptr:
    test    rdi, rdi
    jz      .pgp_null
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .pgp_null
    cmp     edx, [rdi + PFX_CTX_N_RANKS]
    jae     .pgp_null
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_STATE], PFX_SLOT_FREE
    je      .pgp_null
    mov     rcx, [rdi + PFX_CTX_ARENA]
    test    edx, edx
    jz      .pgp_r0
    add     rcx, [rax + PFX_SL_GDN_OFF1]
    mov     rax, rcx
    ret
.pgp_r0:
    add     rcx, [rax + PFX_SL_GDN_OFF0]
    mov     rax, rcx
    ret
.pgp_null:
    xor     eax, eax
    ret

; const void *pfx_handle_read_kv_block(PfxCtx *ctx [rdi], u32 slot_or_handle [esi],
;                                      u32 blk_idx [edx], u32 rank [ecx]) -> rax or NULL
pfx_handle_read_kv_block:
    test    rdi, rdi
    jz      .prk_null
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .prk_null
    cmp     ecx, [rdi + PFX_CTX_N_RANKS]
    jae     .prk_null
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_STATE], PFX_SLOT_FREE
    je      .prk_null
    cmp     edx, [rax + PFX_SL_N_KV_BLKS]
    jae     .prk_null
    mov     r8, [rdi + PFX_CTX_ARENA]
    add     r8, [rax + PFX_SL_KV_TBL_OFF]
    mov     esi, [r8 + rdx*4]
    mov     edx, ecx
    jmp     _pfx_kv_block_ptr
.prk_null:
    xor     eax, eax
    ret

; void *pfx_handle_cow_kv_block(PfxCtx *ctx [rdi], u32 handle_id [esi],
;                               u32 blk_idx [edx], u32 rank [ecx]) -> writable host ptr or NULL
pfx_handle_cow_kv_block:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    test    rdi, rdi
    jz      .pcw_null
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .pcw_null
    cmp     ecx, [rdi + PFX_CTX_N_RANKS]
    jae     .pcw_null

    mov     rbx, rdi
    mov     r12d, edx
    mov     r13d, ecx
    call    _pfx_slot_ptr
    mov     rbp, rax
    cmp     dword [rbp + PFX_SL_STATE], PFX_SLOT_HANDLE
    jne     .pcw_null
    cmp     r12d, [rbp + PFX_SL_N_KV_BLKS]
    jae     .pcw_null

    mov     r14, [rbx + PFX_CTX_ARENA]
    add     r14, [rbp + PFX_SL_KV_TBL_OFF]
    mov     r15d, [r14 + r12*4]

    mov     r8, [rbx + PFX_CTX_KV_REFS_PTR]
    cmp     dword [r8 + r15*4], 1
    jbe     .pcw_ret_ptr

    mov     rdi, rbx
    mov     esi, 1
    call    _pfx_ensure_kv_blocks
    mov     r8, [rbx + PFX_CTX_KV_REFS_PTR]
    cmp     dword [r8 + r15*4], 1
    jbe     .pcw_ret_ptr
    test    eax, eax
    js      .pcw_null

    mov     rdi, rbx
    call    _pfx_kv_alloc_blk
    cmp     eax, PFX_INVALID_ID
    je      .pcw_null
    mov     [rsp + 0], eax

    mov     rdi, rbx
    mov     esi, eax
    xor     edx, edx
    call    _pfx_kv_block_ptr
    push    rax
    mov     rdi, rbx
    mov     esi, r15d
    xor     edx, edx
    call    _pfx_kv_block_ptr
    pop     rsi
    mov     rdx, rax
    mov     rcx, [rbx + PFX_CTX_KV_BLK_BYTES]
    mov     eax, [rbx + PFX_CTX_N_RANKS]
    imul    rcx, rax
    mov     rdi, rbx
    call    _pfx_copy_bulk

    mov     eax, [rsp + 0]
    mov     [r14 + r12*4], eax
    mov     rdi, rbx
    mov     esi, r15d
    call    _pfx_kv_release_blk
    inc     qword [rbx + PFX_CTX_COW_SPLITS]
    mov     r15d, [rsp + 0]

.pcw_ret_ptr:
    mov     rdi, rbx
    mov     esi, r15d
    mov     edx, r13d
    call    _pfx_kv_block_ptr
    jmp     .pcw_ret
.pcw_null:
    xor     eax, eax
.pcw_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 8. Namespace Salt, M-RoPE Delta & Async DMA In-Flight Flag Helpers
; ============================================================================

; void pfx_set_namespace_salt(PfxCtx *ctx [rdi], u64 salt [rsi])
; Isolates prefix cache namespaces across Loop T, LoopCD params, and vision
; image hashes so distinct modes never poison each other's prefix slots.
pfx_set_namespace_salt:
    test    rdi, rdi
    jz      .psns_done
    mov     [rdi + PFX_CTX_NS_SALT], rsi
.psns_done:
    ret

; u64 pfx_get_namespace_salt(const PfxCtx *ctx [rdi]) -> rax
pfx_get_namespace_salt:
    test    rdi, rdi
    jz      .pgns_z
    mov     rax, [rdi + PFX_CTX_NS_SALT]
    ret
.pgns_z:
    xor     eax, eax
    ret

; u32 pfx_kv_blk_bytes_per_layer(u32 kv_mode [edi]) -> eax
; Returns exact 64-token KV block byte count per full-attention layer per rank:
;   0 (FP16)     -> 131,072 B (64 * 2,048)
;   1 (Q8_0_64)  ->  69,632 B (64 * 1,088)
;   2 (FP4-NoPE) ->  40,960 B (64 *   640)
;   3 (K8V4)     ->  53,248 B (64 *   832 = 32768 K_q8 + 2048 K_sc + 16384 V_fp4 + 2048 V_sc)
pfx_kv_blk_bytes_per_layer:
    cmp     edi, PFX_KV_MODE_FP16
    je      .pkb_fp16
    cmp     edi, PFX_KV_MODE_Q8
    je      .pkb_q8
    cmp     edi, PFX_KV_MODE_FP4_NOPE
    je      .pkb_fp4
    cmp     edi, PFX_KV_MODE_K8V4
    je      .pkb_k8v4
    xor     eax, eax
    ret
.pkb_fp16:
    mov     eax, PFX_KV_BLK_FP16_L
    ret
.pkb_q8:
    mov     eax, PFX_KV_BLK_Q8_L
    ret
.pkb_fp4:
    mov     eax, PFX_KV_BLK_FP4_L
    ret
.pkb_k8v4:
    mov     eax, PFX_KV_BLK_K8V4_L
    ret

; u64 pfx_mix_kv_salt(u64 base_salt [rdi], u32 kv_mode [esi], u64 v_center_hash [rdx]) -> rax
; Isolates URC kv_mode=3 (K8V4) namespaces from Q8_0_64, FP4-NoPE, and between
; uncentered (v_center_hash == 0) vs centered (v_center_hash != 0) K8V4 runs.
; Preserves exact legacy salt (base_salt ^ v_center_hash) for kv_mode 0..2.
pfx_mix_kv_salt:
    cmp     esi, PFX_KV_MODE_K8V4
    jne     .pmks_legacy
    mov     rax, PFX_K8V4_SALT_TAG
    xor     rdi, rax
    xor     rdi, rdx
    mov     esi, PFX_KV_MODE_K8V4
    jmp     pfx_hash_finalize
.pmks_legacy:
    mov     rax, rdi
    xor     rax, rdx
    ret

; void pfx_set_rope_delta(PfxCtx *ctx [rdi], i32 rope_delta [esi])
; Sets default M-RoPE position delta stamped onto newly inserted checkpoints.
pfx_set_rope_delta:
    test    rdi, rdi
    jz      .psrd_done
    mov     [rdi + PFX_CTX_CUR_ROPE_DELTA], esi
.psrd_done:
    ret

; i64 pfx_slot_set_rope_delta(PfxCtx *ctx [rdi], u32 slot_id [esi], i32 rope_delta [edx])
pfx_slot_set_rope_delta:
    test    rdi, rdi
    jz      .ssrd_inv
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .ssrd_inv
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_STATE], PFX_SLOT_FREE
    je      .ssrd_inv
    mov     [rax + PFX_SL_ROPE_DELTA], edx
    xor     eax, eax
    ret
.ssrd_inv:
    mov     rax, PFX_ERR_INVALID
    ret

; i64 pfx_slot_get_rope_delta(const PfxCtx *ctx [rdi], u32 slot_id [esi], i32 *out_delta [rdx])
pfx_slot_get_rope_delta:
    test    rdi, rdi
    jz      .sgrd_inv
    test    rdx, rdx
    jz      .sgrd_inv
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .sgrd_inv
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_STATE], PFX_SLOT_FREE
    je      .sgrd_inv
    mov     ecx, [rax + PFX_SL_ROPE_DELTA]
    mov     [rdx], ecx
    xor     eax, eax
    ret
.sgrd_inv:
    mov     rax, PFX_ERR_INVALID
    ret

; i64 pfx_slot_set_flags(PfxCtx *ctx [rdi], u32 slot_id [esi],
;                        u32 set_mask [edx], u32 clr_mask [ecx]) -> 0 ok, <0 err
; Used to mark/clear PFX_SLF_DMA_INFLIGHT around async Copy Engine transfers.
pfx_slot_set_flags:
    test    rdi, rdi
    jz      .ssf_inv
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .ssf_inv
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_STATE], PFX_SLOT_FREE
    je      .ssf_inv
    mov     r8d, [rax + PFX_SL_FLAGS]
    not     ecx
    and     r8d, ecx
    or      r8d, edx
    mov     [rax + PFX_SL_FLAGS], r8d
    xor     eax, eax
    ret
.ssf_inv:
    mov     rax, PFX_ERR_INVALID
    ret

; i64 pfx_slot_get_flags(PfxCtx *ctx [rdi], u32 slot_id [esi], u32 *out_flags [rdx]) -> 0 ok, <0 err
pfx_slot_get_flags:
    test    rdi, rdi
    jz      .sgf_inv
    test    rdx, rdx
    jz      .sgf_inv
    cmp     esi, [rdi + PFX_CTX_MAX_SLOTS]
    jae     .sgf_inv
    push    rdx
    call    _pfx_slot_ptr
    pop     rdx
    cmp     dword [rax + PFX_SL_STATE], PFX_SLOT_FREE
    je      .sgf_inv
    mov     ecx, [rax + PFX_SL_FLAGS]
    mov     [rdx], ecx
    xor     eax, eax
    ret
.sgf_inv:
    mov     rax, PFX_ERR_INVALID
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
section .text

%endif ; PREFIX_CACHE_X86_INC
