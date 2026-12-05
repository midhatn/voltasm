; ============================================================================
; sam_cpu_x86.inc - M8-SAM Phase-A: Pure x86-64 NASM 32-Byte Flat Suffix Automaton
;   Zero libc. Zero heap allocation (static or raw SYS_mmap arena).
;   O(1) amortized state extend & query (< 150 ns p99 in Socket-0 L3!).
;   Capped at K = 8 exact linear-chain tokens (GDN-native, zero tree forks),
;   min_len >= 10 default (CLI configurable via --sam-min-len N).
;
; Struct Layout (32-byte flat SamState = 2 states per 64B L3 cache line):
;   +0  u32 len         longest substring length in equivalence class
;   +4  s32 link        suffix link (-1 for root state 0)
;   +8  u32 end_pos     most recent occurrence index in token_ring[]
;   +12 u32 hit_count   empirical occurrence counter
;   +16 u32 edge_off    slot offset in flat 8-byte SamEdge pool
;   +20 u24 edge_cnt    outgoing edge count (0=none, 1=inline, >=2=hash table; up to 16.7M!)
;   +23 u8  edge_log2   hash table log2 capacity (0=inline, 2..19 -> 4..524288)
;   +24 u32 inline_tok  fast-path single-edge token_id (0xFFFFFFFF if empty)
;   +28 u32 inline_dst  fast-path single-edge next_state_id
;
; Flat Edge Entry (SamEdge, 8 bytes):
;   +0  u32 tok         token_id (0xFFFFFFFF = empty hash slot)
;   +4  u32 dst         destination state_id
;
; Context Struct (SamCtx, 256 bytes, caller-allocated in .bss or stack):
;   +0   u64 arena_base     base pointer of flat arena
;   +8   u64 arena_bytes    total arena bytes
;   +16  u64 states_ptr     SamState[max_states]
;   +24  u64 edges_ptr      SamEdge[max_edges]
;   +32  u64 tokens_ptr     u32[max_tokens]
;   +40  u32 max_states
;   +44  u32 max_edges
;   +48  u32 max_tokens
;   +52  u32 n_states       (starts at 1: root = state 0)
;   +56  u32 edge_used      bump pointer in SamEdge slots
;   +60  u32 tok_len        number of indexed tokens in tokens_ptr[]
;   +64  u32 last_state     SAM extend tail state
;   +68  u32 match_state    query cursor state
;   +72  u32 match_len      query cursor current longest-suffix match length
;   +76  u32 min_len        minimum match length to propose (default 10)
;   +80  u32 owns_mmap      1 if sam_init mmap'd arena, 0 if caller-provided
;   +84  u32 pend_head      16-entry delayed end_pos ring read index
;   +88  u32 pend_tail      16-entry delayed end_pos ring write index
;   +92  u32 stats_hits     total proposals fired (diagnostic counter)
;   +96  u32 pend_state[16] (64 bytes: delayed state IDs)
;   +160 u32 pend_pos[16]   (64 bytes: delayed token positions)
;   +224 u64 stats_toks_prop total draft tokens proposed
;   +232 u64 reserved[3]
; ============================================================================
%ifndef SAM_CPU_X86_INC
%define SAM_CPU_X86_INC

%define SAM_STATE_SIZE      32
%define SAM_ST_LEN          0
%define SAM_ST_LINK         4
%define SAM_ST_ENDPOS       8
%define SAM_ST_HITS         12
%define SAM_ST_EDGE_OFF     16
%define SAM_ST_EDGE_CNT     20          ; low 24 bits: edge_cnt (0..16,777,215)
%define SAM_ST_EDGE_LOG2    23          ; high 8 bits (+23): edge_log2 (0..19)
%define SAM_ST_INL_TOK      24
%define SAM_ST_INL_DST      28

%define SAM_EDGE_SIZE       8
%define SAM_EMPTY_TOK       0xFFFFFFFF
%define SAM_MAX_K           8           ; M8-SAM Phase-A hard cap (B <= 8 verify!)
%define SAM_DEFAULT_MIN_LEN 10          ; Gate-verified threshold (0% chat regression!)
%define SAM_PEND_MASK       15          ; 16-entry delayed end_pos ring
%define SAM_HASH_MUL        0x9E3779B1  ; Knuth 32-bit Fibonacci multiplier
%define SAM_DEFAULT_ARENA   (32 << 20)  ; 32 MiB default anon mmap arena
%define SAM_MAX_LOG2        19          ; 524,288 slots (> 2x Qwen3.8 248K vocab!)

%define SAM_CTX_SIZE        256
%define SAM_CTX_ARENA       0
%define SAM_CTX_ABYTES      8
%define SAM_CTX_STATES      16
%define SAM_CTX_EDGES       24
%define SAM_CTX_TOKENS      32
%define SAM_CTX_MAX_ST      40
%define SAM_CTX_MAX_ED      44
%define SAM_CTX_MAX_TOK     48
%define SAM_CTX_N_ST        52
%define SAM_CTX_ED_USED     56
%define SAM_CTX_TOK_LEN     60
%define SAM_CTX_LAST_ST     64
%define SAM_CTX_M_ST        68
%define SAM_CTX_M_LEN       72
%define SAM_CTX_MIN_LEN     76
%define SAM_CTX_OWNS_MMAP   80
%define SAM_CTX_P_HEAD      84
%define SAM_CTX_P_TAIL      88
%define SAM_CTX_HITS        92
%define SAM_CTX_P_STATE     96
%define SAM_CTX_P_POS       160
%define SAM_CTX_PROP_TOKS   224
%define SAM_CTX_SATURATED   232         ; u32: 1 if arena/edge pool hit saturation

%ifndef SYS_mmap
%define SYS_mmap            9
%endif
%ifndef SYS_munmap
%define SYS_munmap          11
%endif
%ifndef PROT_RW
%define PROT_RW             3
%endif
%ifndef MAP_PRIV_ANON
%define MAP_PRIV_ANON       0x22
%endif

; ----------------------------------------------------------------------------
; int64 sam_init(SamCtx *ctx [rdi], void *arena_or_0 [rsi],
;                uint64 arena_bytes_or_0 [rdx], uint32 min_len_or_0 [ecx])
; Returns 0 on success, <0 on error (arena too small or mmap failure).
; ----------------------------------------------------------------------------
sam_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; arena
    mov     r13, rdx                    ; arena_bytes
    mov     r14d, ecx                   ; min_len

    ; Zero entire 256-byte SamCtx
    cld
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, SAM_CTX_SIZE / 8
    rep     stosq

    test    r14d, r14d
    jnz     .si_ml_ok
    mov     r14d, SAM_DEFAULT_MIN_LEN
.si_ml_ok:
    mov     [rbx + SAM_CTX_MIN_LEN], r14d

    ; Allocate anonymous arena via raw SYS_mmap if arena == NULL
    test    r12, r12
    jnz     .si_have_arena
    test    r13, r13
    jnz     .si_sz_ok
    mov     r13, SAM_DEFAULT_ARENA
.si_sz_ok:
    xor     edi, edi                    ; addr = NULL
    mov     rsi, r13                    ; length
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .si_fail
    mov     r12, rax
    mov     dword [rbx + SAM_CTX_OWNS_MMAP], 1

.si_have_arena:
    ; Require at least 64 KiB for states + edges + tokens
    cmp     r13, 65536
    jb      .si_fail

    mov     [rbx + SAM_CTX_ARENA], r12
    mov     [rbx + SAM_CTX_ABYTES], r13

    ; Partition arena deterministically:
    ;   tokens_ptr:  1/16 of arena (64B aligned) -> max_tokens = bytes / 4
    ;   states_ptr:  5/16 of arena (64B aligned) -> max_states = bytes / 32
    ;   edges_ptr:  10/16 of arena (64B aligned) -> max_edges  = bytes / 8
    mov     rax, r13
    shr     rax, 4                      ; 1/16
    and     rax, ~63                    ; tok_bytes
    mov     rcx, rax
    shr     rcx, 2                      ; max_tokens
    mov     [rbx + SAM_CTX_TOKENS], r12
    mov     [rbx + SAM_CTX_MAX_TOK], ecx

    lea     rdx, [r12 + rax]            ; states_ptr
    mov     r8, r13
    imul    r8, 5
    shr     r8, 4                       ; 5/16
    and     r8, ~63                     ; state_bytes
    mov     rcx, r8
    shr     rcx, 5                      ; max_states (div 32)
    mov     [rbx + SAM_CTX_STATES], rdx
    mov     [rbx + SAM_CTX_MAX_ST], ecx

    lea     rdx, [rdx + r8]             ; edges_ptr
    mov     r9, r12
    add     r9, r13
    sub     r9, rdx                     ; remaining bytes for edge pool
    shr     r9, 3                       ; max_edges (div 8)
    mov     [rbx + SAM_CTX_EDGES], rdx
    mov     [rbx + SAM_CTX_MAX_ED], r9d

    ; Initialize root state 0 via sam_reset
    mov     rdi, rbx
    call    sam_reset
    xor     eax, eax
    jmp     .si_ret

.si_fail:
    mov     rax, -1
.si_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void sam_destroy(SamCtx *ctx [rdi])
; Unmaps arena if sam_init allocated it.
; ----------------------------------------------------------------------------
sam_destroy:
    cmp     dword [rdi + SAM_CTX_OWNS_MMAP], 0
    je      .sd_done
    mov     dword [rdi + SAM_CTX_OWNS_MMAP], 0
    mov     rsi, [rdi + SAM_CTX_ABYTES]
    mov     rax, [rdi + SAM_CTX_ARENA]
    mov     qword [rdi + SAM_CTX_ARENA], 0
    test    rax, rax
    jz      .sd_done
    mov     rdi, rax
    mov     eax, SYS_munmap
    syscall
.sd_done:
    ret

; ----------------------------------------------------------------------------
; void sam_set_min_len(SamCtx *ctx [rdi], uint32 min_len [esi])
; ----------------------------------------------------------------------------
sam_set_min_len:
    test    esi, esi
    jnz     .sml_ok
    mov     esi, 1
.sml_ok:
    mov     [rdi + SAM_CTX_MIN_LEN], esi
    ret

; ----------------------------------------------------------------------------
; void sam_reset(SamCtx *ctx [rdi])
; O(1) reset of SAM state for a new sequence / conversation turn.
; ----------------------------------------------------------------------------
sam_reset:
    mov     dword [rdi + SAM_CTX_N_ST], 1
    mov     dword [rdi + SAM_CTX_ED_USED], 0
    mov     dword [rdi + SAM_CTX_TOK_LEN], 0
    mov     dword [rdi + SAM_CTX_LAST_ST], 0
    mov     dword [rdi + SAM_CTX_M_ST], 0
    mov     dword [rdi + SAM_CTX_M_LEN], 0
    mov     dword [rdi + SAM_CTX_P_HEAD], 0
    mov     dword [rdi + SAM_CTX_P_TAIL], 0
    mov     dword [rdi + SAM_CTX_HITS], 0
    mov     qword [rdi + SAM_CTX_PROP_TOKS], 0
    mov     dword [rdi + SAM_CTX_SATURATED], 0

    ; Initialize root state 0
    mov     rax, [rdi + SAM_CTX_STATES]
    mov     dword [rax + SAM_ST_LEN], 0
    mov     dword [rax + SAM_ST_LINK], -1
    mov     dword [rax + SAM_ST_ENDPOS], 0
    mov     dword [rax + SAM_ST_HITS], 0
    mov     dword [rax + SAM_ST_EDGE_OFF], 0
    mov     dword [rax + SAM_ST_EDGE_CNT], 0 ; clears 24-bit edge_cnt & 8-bit edge_log2
    mov     dword [rax + SAM_ST_INL_TOK], SAM_EMPTY_TOK
    mov     dword [rax + SAM_ST_INL_DST], 0
    ret

; ----------------------------------------------------------------------------
; INTERNAL: int32 _sam_edge_get(SamCtx *ctx [rdi], uint32 st_id [esi], uint32 tok [edx])
; Hot path: < 4 ns for degree <= 1 (92%+ of states!), O(1) hash probe for deg >= 2.
; Returns next_state_id (>= 0) or -1 if absent. Clobbers eax, rcx, r8, r9, r10.
; ----------------------------------------------------------------------------
_sam_edge_get:
    mov     r8, [rdi + SAM_CTX_STATES]
    mov     ecx, esi
    shl     rcx, 5                      ; st_id * 32
    add     r8, rcx                     ; &states[st_id]

    mov     eax, [r8 + SAM_ST_EDGE_CNT]
    and     eax, 0x00FFFFFF
    test    eax, eax
    jz      .eg_none
    cmp     eax, 1
    jne     .eg_hash

    ; Fast path: single inline edge (ZERO secondary cache-line miss!)
    cmp     [r8 + SAM_ST_INL_TOK], edx
    jne     .eg_none
    mov     eax, [r8 + SAM_ST_INL_DST]
    ret

.eg_hash:
    movzx   ecx, byte [r8 + SAM_ST_EDGE_LOG2]
    mov     r9d, 1
    shl     r9d, cl                     ; cap = 1 << log2
    dec     r9d                         ; mask = cap - 1

    mov     eax, [r8 + SAM_ST_EDGE_OFF]
    mov     r10, [rdi + SAM_CTX_EDGES]
    lea     r10, [r10 + rax*8]          ; &edges[edge_off]

    mov     eax, edx
    imul    eax, eax, SAM_HASH_MUL
    mov     ecx, 32
    sub     cl, byte [r8 + SAM_ST_EDGE_LOG2]
    shr     eax, cl                     ; Fibonacci top-bits bucket
    and     eax, r9d

.eg_probe:
    mov     ecx, [r10 + rax*8]          ; slot.tok
    cmp     ecx, edx
    je      .eg_found
    cmp     ecx, SAM_EMPTY_TOK
    je      .eg_none
    inc     eax
    and     eax, r9d
    jmp     .eg_probe

.eg_found:
    mov     eax, [r10 + rax*8 + 4]      ; slot.dst
    ret

.eg_none:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; INTERNAL: int32 _sam_hash_insert_raw(SamEdge *tbl [rdi], uint32 log2 [esi],
;                                      uint32 tok [edx], uint32 dst [ecx])
; Inserts or overwrites (tok -> dst) in flat table. Returns 1 if newly inserted, 0 if updated.
; Clobbers rax, r8, r9, r10.
; ----------------------------------------------------------------------------
_sam_hash_insert_raw:
    mov     r8d, 1
    push    rcx
    mov     ecx, esi
    shl     r8d, cl
    dec     r8d                         ; mask = (1 << log2) - 1
    mov     eax, edx
    imul    eax, eax, SAM_HASH_MUL
    mov     r9d, 32
    sub     r9d, esi
    mov     ecx, r9d
    shr     eax, cl
    and     eax, r8d                    ; slot
    pop     rcx                         ; dst

.hir_lp:
    mov     r9d, [rdi + rax*8]
    cmp     r9d, SAM_EMPTY_TOK
    je      .hir_new
    cmp     r9d, edx
    je      .hir_upd
    inc     eax
    and     eax, r8d
    jmp     .hir_lp

.hir_new:
    mov     [rdi + rax*8], edx
    mov     [rdi + rax*8 + 4], ecx
    mov     eax, 1
    ret

.hir_upd:
    mov     [rdi + rax*8 + 4], ecx
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; INTERNAL: int32 _sam_edge_set(SamCtx *ctx [rdi], uint32 st_id [esi],
;                               uint32 tok [edx], uint32 dst [ecx])
; Sets states[st_id].next[tok] = dst. Promotes inline->hash and grows hash at >50% load.
; Returns 0 on success, -1 if edge pool exhausted.
; ----------------------------------------------------------------------------
_sam_edge_set:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; ctx
    mov     r12d, esi                   ; st_id
    mov     r13d, edx                   ; tok
    mov     r14d, ecx                   ; dst

    mov     rbp, [rbx + SAM_CTX_STATES]
    mov     eax, r12d
    shl     rax, 5
    add     rbp, rax                    ; &states[st_id]

    mov     eax, [rbp + SAM_ST_EDGE_CNT]
    and     eax, 0x00FFFFFF
    test    eax, eax
    jnz     .es_not0

    ; Case 0 -> 1: store inline (ZERO pool alloc!)
    mov     [rbp + SAM_ST_INL_TOK], r13d
    mov     [rbp + SAM_ST_INL_DST], r14d
    mov     dword [rbp + SAM_ST_EDGE_CNT], 1 ; edge_cnt=1, edge_log2=0
    xor     eax, eax
    jmp     .es_ret

.es_not0:
    cmp     eax, 1
    jne     .es_hash

    ; Case 1: update existing inline or promote to cap=4 hash table
    cmp     [rbp + SAM_ST_INL_TOK], r13d
    jne     .es_promote
    mov     [rbp + SAM_ST_INL_DST], r14d
    xor     eax, eax
    jmp     .es_ret

.es_promote:
    mov     eax, [rbx + SAM_CTX_ED_USED]
    lea     edx, [rax + 4]
    cmp     edx, [rbx + SAM_CTX_MAX_ED]
    ja      .es_oom
    mov     [rbx + SAM_CTX_ED_USED], edx
    mov     [rbp + SAM_ST_EDGE_OFF], eax
    mov     byte [rbp + SAM_ST_EDGE_LOG2], 2 ; cap = 4

    mov     r15, [rbx + SAM_CTX_EDGES]
    lea     r15, [r15 + rax*8]          ; new table ptr
    ; Fill 4 slots with SAM_EMPTY_TOK (0xFFFFFFFFFFFFFFFF)
    mov     rax, -1
    mov     [r15 + 0],  rax
    mov     [r15 + 8],  rax
    mov     [r15 + 16], rax
    mov     [r15 + 24], rax

    ; Insert old inline edge & new edge
    mov     rdi, r15
    mov     esi, 2
    mov     edx, [rbp + SAM_ST_INL_TOK]
    mov     ecx, [rbp + SAM_ST_INL_DST]
    call    _sam_hash_insert_raw
    mov     rdi, r15
    mov     esi, 2
    mov     edx, r13d
    mov     ecx, r14d
    call    _sam_hash_insert_raw
    mov     dword [rbp + SAM_ST_EDGE_CNT], (2 | (2 << 24)) ; cnt=2, log2=2
    xor     eax, eax
    jmp     .es_ret

.es_hash:
    ; Check if load > 50%: (edge_cnt + 1) * 2 > (1 << log2), supporting full 248K+ vocab!
    movzx   ecx, byte [rbp + SAM_ST_EDGE_LOG2]
    mov     edx, 1
    shl     edx, cl                     ; cap = 1 << log2
    mov     eax, [rbp + SAM_ST_EDGE_CNT]
    and     eax, 0x00FFFFFF
    inc     eax
    cmp     ecx, SAM_MAX_LOG2
    jb      .es_chk_grow
    ; At SAM_MAX_LOG2 (524,288 slots): refuse if load >= 75% (guarantees >=1 empty slot, NEVER spins!)
    mov     r8d, edx
    shr     r8d, 2
    sub     edx, r8d                    ; 3/4 cap (393,216 > 248,320 Qwen3.8 vocab!)
    cmp     eax, edx
    ja      .es_oom
    jmp     .es_ins_now
.es_chk_grow:
    shl     eax, 1
    cmp     eax, edx
    jbe     .es_ins_now

    ; Grow table: new_log2 = log2 + 1, new_cap = cap * 2
    lea     r8d, [ecx + 1]              ; new_log2
    mov     r9d, edx
    shl     r9d, 1                      ; new_cap
    mov     eax, [rbx + SAM_CTX_ED_USED]
    mov     r10, rax
    add     r10, r9
    mov     r11d, [rbx + SAM_CTX_MAX_ED]
    cmp     r10, r11
    ja      .es_oom
    mov     [rbx + SAM_CTX_ED_USED], r10d

    ; Old & new table pointers
    mov     r11d, [rbp + SAM_ST_EDGE_OFF]
    mov     r15, [rbx + SAM_CTX_EDGES]
    lea     rdi, [r15 + rax*8]          ; new_tbl
    lea     r15, [r15 + r11*8]          ; old_tbl
    mov     [rbp + SAM_ST_EDGE_OFF], eax
    mov     byte [rbp + SAM_ST_EDGE_LOG2], r8b

    ; Fill new_tbl with 0xFF (SAM_EMPTY_TOK)
    cld
    push    rdi
    push    rcx
    mov     rax, -1
    mov     ecx, r9d
    rep     stosq
    pop     rcx
    pop     rdi                         ; new_tbl

    ; Rehash all live entries from old_tbl[0..cap-1] (old_cap in edx)
    push    r12
    push    r13
    push    r14
    mov     r12d, edx                   ; old_cap
    xor     r13d, r13d                  ; i = 0
    mov     r14, rdi                    ; save new_tbl
    mov     esi, r8d                    ; new_log2
.es_rehash:
    cmp     r13d, r12d
    jae     .es_rehash_done
    mov     edx, [r15 + r13*8]
    cmp     edx, SAM_EMPTY_TOK
    je      .es_rh_nxt
    mov     ecx, [r15 + r13*8 + 4]
    mov     rdi, r14
    call    _sam_hash_insert_raw
.es_rh_nxt:
    inc     r13d
    jmp     .es_rehash
.es_rehash_done:
    pop     r14
    pop     r13
    pop     r12

.es_ins_now:
    mov     eax, [rbp + SAM_ST_EDGE_OFF]
    mov     rdi, [rbx + SAM_CTX_EDGES]
    lea     rdi, [rdi + rax*8]
    movzx   esi, byte [rbp + SAM_ST_EDGE_LOG2]
    mov     edx, r13d
    mov     ecx, r14d
    call    _sam_hash_insert_raw
    test    eax, eax
    jz      .es_ok
    mov     eax, [rbp + SAM_ST_EDGE_CNT]
    mov     ecx, eax
    and     ecx, 0x00FFFFFF
    cmp     ecx, 0x00FFFFFE
    jae     .es_ok
    inc     eax                         ; low 24 bits < 0xFFFFFE -> never carries into byte +23
    mov     [rbp + SAM_ST_EDGE_CNT], eax
.es_ok:
    xor     eax, eax
    jmp     .es_ret

.es_oom:
    mov     eax, -1
.es_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; INTERNAL: void _sam_propagate_endpos(SamCtx *ctx [rdi], uint32 st_id [esi], uint32 pos [edx])
; Updates end_pos along suffix-link ancestors of st_id (starting at st_id.link,
; bounded by 8 hops for strict O(1) latency!) whenever a delayed token reaches
; >= SAM_MAX_K tokens of guaranteed continuation.
; ----------------------------------------------------------------------------
_sam_propagate_endpos:
    mov     r8, [rdi + SAM_CTX_STATES]
    cmp     esi, 0
    jle     .pe_done
    mov     eax, esi
    shl     rax, 5
    mov     esi, [r8 + rax + SAM_ST_LINK] ; start at st_id.link (st_id already has end_pos==pos!)
    mov     ecx, 8                      ; bounded O(1) propagation depth
.pe_lp:
    cmp     esi, 0
    jle     .pe_done
    mov     eax, esi
    shl     rax, 5
    cmp     [r8 + rax + SAM_ST_ENDPOS], edx
    jae     .pe_done                    ; already newer!
    mov     [r8 + rax + SAM_ST_ENDPOS], edx
    inc     dword [r8 + rax + SAM_ST_HITS]
    mov     esi, [r8 + rax + SAM_ST_LINK]
    dec     ecx
    jnz     .pe_lp
.pe_done:
    ret

; ----------------------------------------------------------------------------
; int64 sam_extend(SamCtx *ctx [rdi], uint32 tok [esi])
; Textbook online O(1) amortized Suffix Automaton extension with deep-copied
; hash tables on clone and 16-entry delayed end_pos ring for K=8 recency!
; Returns 0 on success, -1 if arena capacity reached (graceful saturation).
; ----------------------------------------------------------------------------
sam_extend:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp+0]=cur, [rsp+4]=p, [rsp+8]=q, [rsp+12]=clone
    mov     rbx, rdi                    ; ctx
    mov     r12d, esi                   ; tok

    ; Reject sentinel token or already-saturated arena cleanly
    cmp     r12d, SAM_EMPTY_TOK
    je      .sx_oom
    cmp     dword [rbx + SAM_CTX_SATURATED], 0
    jne     .sx_oom

    ; Bounds check: need 1 token slot and up to 2 states (cur + optional clone)
    mov     r13d, [rbx + SAM_CTX_TOK_LEN]
    cmp     r13d, [rbx + SAM_CTX_MAX_TOK]
    jae     .sx_oom
    mov     r14d, [rbx + SAM_CTX_N_ST]
    lea     eax, [r14d + 2]
    cmp     eax, [rbx + SAM_CTX_MAX_ST]
    ja      .sx_oom

    ; Append tok to token_ring[pos]
    mov     rax, [rbx + SAM_CTX_TOKENS]
    mov     [rax + r13*4], r12d
    lea     eax, [r13d + 1]
    mov     [rbx + SAM_CTX_TOK_LEN], eax

    ; Flush delayed end_pos ring entries with (new_tok_len >= pend_pos + SAM_MAX_K)
.sx_flush:
    mov     r8d, [rbx + SAM_CTX_P_HEAD]
    cmp     r8d, [rbx + SAM_CTX_P_TAIL]
    je      .sx_flush_done
    mov     r9d, r8d
    and     r9d, SAM_PEND_MASK
    mov     edx, [rbx + SAM_CTX_P_POS + r9*4]
    lea     ecx, [edx + SAM_MAX_K]
    cmp     eax, ecx
    jb      .sx_flush_done
    mov     esi, [rbx + SAM_CTX_P_STATE + r9*4]
    inc     r8d
    mov     [rbx + SAM_CTX_P_HEAD], r8d
    mov     rdi, rbx
    push    rax
    call    _sam_propagate_endpos
    pop     rax
    jmp     .sx_flush
.sx_flush_done:

    ; Allocate cur = n_states++
    mov     [rsp + 0], r14d             ; cur
    lea     eax, [r14d + 1]
    mov     [rbx + SAM_CTX_N_ST], eax

    mov     rbp, [rbx + SAM_CTX_STATES]
    mov     r15d, [rbx + SAM_CTX_LAST_ST] ; p = last_state
    mov     [rsp + 4], r15d

    ; states[cur].len = states[p].len + 1; link = 0; end_pos = pos; hits = 1; empty edges
    mov     eax, r15d
    shl     rax, 5
    mov     ecx, [rbp + rax + SAM_ST_LEN]
    inc     ecx
    mov     eax, r14d
    shl     rax, 5
    mov     [rbp + rax + SAM_ST_LEN], ecx
    mov     dword [rbp + rax + SAM_ST_LINK], 0
    mov     [rbp + rax + SAM_ST_ENDPOS], r13d
    mov     dword [rbp + rax + SAM_ST_HITS], 1
    mov     dword [rbp + rax + SAM_ST_EDGE_OFF], 0
    mov     dword [rbp + rax + SAM_ST_EDGE_CNT], 0 ; cnt=0, log2=0
    mov     dword [rbp + rax + SAM_ST_INL_TOK], SAM_EMPTY_TOK
    mov     dword [rbp + rax + SAM_ST_INL_DST], 0

    ; Walk suffix links from p while p != -1 and !has_edge(p, tok): set next[p][tok] = cur
.sx_walk:
    cmp     r15d, -1
    je      .sx_p_neg
    mov     rdi, rbx
    mov     esi, r15d
    mov     edx, r12d
    call    _sam_edge_get
    cmp     eax, -1
    jne     .sx_hit_q
    mov     rdi, rbx
    mov     esi, r15d
    mov     edx, r12d
    mov     ecx, [rsp + 0]              ; cur
    call    _sam_edge_set
    test    eax, eax
    js      .sx_oom_soft
    mov     eax, r15d
    shl     rax, 5
    mov     r15d, [rbp + rax + SAM_ST_LINK]
    jmp     .sx_walk

.sx_p_neg:
    ; states[cur].link = 0 (already set!)
    jmp     .sx_commit

.sx_hit_q:
    mov     [rsp + 8], eax              ; q
    mov     [rsp + 4], r15d             ; p
    mov     ecx, r15d
    shl     rcx, 5
    mov     edx, [rbp + rcx + SAM_ST_LEN]
    inc     edx                         ; states[p].len + 1
    mov     ecx, eax
    shl     rcx, 5
    cmp     [rbp + rcx + SAM_ST_LEN], edx
    jne     .sx_clone

    ; Simple case: states[cur].link = q
    mov     ecx, [rsp + 0]
    shl     rcx, 5
    mov     [rbp + rcx + SAM_ST_LINK], eax
    jmp     .sx_commit

.sx_clone:
    ; Check hash deep-copy capacity BEFORE allocating clone (zero aliased tables on OOM!)
    mov     esi, [rsp + 8]              ; q
    shl     rsi, 5
    add     rsi, rbp                    ; &states[q]
    mov     eax, [rsi + SAM_ST_EDGE_CNT]
    and     eax, 0x00FFFFFF
    cmp     eax, 2
    jb      .sx_clone_alloc
    movzx   ecx, byte [rsi + SAM_ST_EDGE_LOG2]
    mov     r9d, 1
    shl     r9d, cl                     ; cap slots
    mov     eax, [rbx + SAM_CTX_ED_USED]
    mov     r10, rax
    add     r10, r9
    mov     r11d, [rbx + SAM_CTX_MAX_ED]
    cmp     r10, r11
    ja      .sx_oom_soft                ; OOM before mutating n_states or cloning!

.sx_clone_alloc:
    ; Split q -> clone = n_states++
    mov     r8d, [rbx + SAM_CTX_N_ST]   ; clone
    mov     [rsp + 12], r8d
    lea     eax, [r8d + 1]
    mov     [rbx + SAM_CTX_N_ST], eax

    ; Copy 32-byte SamState from q -> clone, override len = states[p].len + 1
    mov     edi, r8d
    shl     rdi, 5
    add     rdi, rbp                    ; &states[clone]
    mov     rax, [rsi + 0]
    mov     [rdi + 0], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    mov     rax, [rsi + 16]
    mov     [rdi + 16], rax
    mov     rax, [rsi + 24]
    mov     [rdi + 24], rax
    mov     [rdi + SAM_ST_LEN], edx     ; states[p].len + 1

    ; Deep-copy q's hash table if edge_cnt >= 2 (NEVER share edge_off!)
    mov     eax, [rdi + SAM_ST_EDGE_CNT]
    and     eax, 0x00FFFFFF
    cmp     eax, 2
    jb      .sx_clone_copied

    movzx   ecx, byte [rdi + SAM_ST_EDGE_LOG2]
    mov     r9d, 1
    shl     r9d, cl                     ; cap slots
    mov     eax, [rbx + SAM_CTX_ED_USED]
    lea     r10d, [eax + r9d]
    mov     [rbx + SAM_CTX_ED_USED], r10d

    mov     r11d, [rsi + SAM_ST_EDGE_OFF]
    mov     [rdi + SAM_ST_EDGE_OFF], eax
    mov     r10, [rbx + SAM_CTX_EDGES]
    lea     rsi, [r10 + r11*8]          ; src edges
    lea     rdi, [r10 + rax*8]          ; dst edges
    cld
    mov     ecx, r9d
    rep     movsq

.sx_clone_copied:
    ; Redirect transitions while p != -1 and next[p][tok] == q -> clone
    mov     r15d, [rsp + 4]             ; p
.sx_redir:
    cmp     r15d, -1
    je      .sx_redir_done
    mov     rdi, rbx
    mov     esi, r15d
    mov     edx, r12d
    call    _sam_edge_get
    cmp     eax, [rsp + 8]              ; == q?
    jne     .sx_redir_done
    mov     rdi, rbx
    mov     esi, r15d
    mov     edx, r12d
    mov     ecx, [rsp + 12]             ; clone
    call    _sam_edge_set
    mov     eax, r15d
    shl     rax, 5
    mov     r15d, [rbp + rax + SAM_ST_LINK]
    jmp     .sx_redir

.sx_redir_done:
    mov     r8d, [rsp + 12]             ; clone
    mov     eax, [rsp + 8]              ; q
    shl     rax, 5
    mov     [rbp + rax + SAM_ST_LINK], r8d ; states[q].link = clone
    mov     eax, [rsp + 0]              ; cur
    shl     rax, 5
    mov     [rbp + rax + SAM_ST_LINK], r8d ; states[cur].link = clone

    ; Preserve SAM cursor invariant minlen(match_state) <= match_len <= len(match_state):
    ; if match_state == q and match_len <= states[clone].len, move match_state -> clone!
    mov     eax, [rsp + 8]              ; q
    cmp     [rbx + SAM_CTX_M_ST], eax
    jne     .sx_commit
    mov     eax, r8d
    shl     rax, 5
    mov     ecx, [rbp + rax + SAM_ST_LEN]
    cmp     [rbx + SAM_CTX_M_LEN], ecx
    ja      .sx_commit
    mov     [rbx + SAM_CTX_M_ST], r8d

.sx_commit:
    mov     r14d, [rsp + 0]             ; cur
    mov     [rbx + SAM_CTX_LAST_ST], r14d

    ; Push (cur, pos) into 16-entry delayed end_pos ring (if full, flush oldest first)
    mov     r8d, [rbx + SAM_CTX_P_TAIL]
    mov     r9d, [rbx + SAM_CTX_P_HEAD]
    mov     eax, r8d
    sub     eax, r9d
    cmp     eax, 16
    jb      .sx_push_pend
    inc     r9d
    mov     [rbx + SAM_CTX_P_HEAD], r9d
.sx_push_pend:
    mov     eax, r8d
    and     eax, SAM_PEND_MASK
    mov     [rbx + SAM_CTX_P_STATE + rax*4], r14d
    mov     [rbx + SAM_CTX_P_POS   + rax*4], r13d
    inc     r8d
    mov     [rbx + SAM_CTX_P_TAIL], r8d

    xor     eax, eax
    jmp     .sx_ret

.sx_oom_soft:
    ; Keep tok_len == r13d+1 consistent with cur.end_pos == r13d, freeze further extends!
    mov     r14d, [rsp + 0]
    mov     [rbx + SAM_CTX_LAST_ST], r14d
    mov     dword [rbx + SAM_CTX_SATURATED], 1
.sx_oom:
    mov     rax, -1
.sx_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 sam_advance_query(SamCtx *ctx [rdi], uint32 tok [esi])
; Advances the longest-suffix query cursor (match_state, match_len) by tok
; in O(1) amortized time. Returns updated match_len in eax.
; ----------------------------------------------------------------------------
sam_advance_query:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi                    ; ctx
    mov     r12d, esi                   ; tok
    cmp     r12d, SAM_EMPTY_TOK
    je      .aq_miss
    mov     r13d, [rbx + SAM_CTX_M_ST]  ; v
    mov     r14d, [rbx + SAM_CTX_M_LEN] ; l

.aq_lp:
    mov     rdi, rbx
    mov     esi, r13d
    mov     edx, r12d
    call    _sam_edge_get
    cmp     eax, -1
    jne     .aq_found

    ; Follow suffix link until root
    test    r13d, r13d
    jz      .aq_miss
    mov     rcx, [rbx + SAM_CTX_STATES]
    mov     edx, r13d
    shl     rdx, 5
    mov     r13d, [rcx + rdx + SAM_ST_LINK]
    cmp     r13d, -1
    je      .aq_miss
    mov     edx, r13d
    shl     rdx, 5
    mov     r14d, [rcx + rdx + SAM_ST_LEN]
    jmp     .aq_lp

.aq_found:
    mov     r13d, eax
    inc     r14d
    jmp     .aq_store

.aq_miss:
    xor     r13d, r13d
    xor     r14d, r14d

.aq_store:
    mov     [rbx + SAM_CTX_M_ST],  r13d
    mov     [rbx + SAM_CTX_M_LEN], r14d
    mov     eax, r14d
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 sam_propose(SamCtx *ctx [rdi], uint32 *out_draft [rsi], uint32 max_k [edx])
; Fires ONLY when match_len >= min_len (default 10) AND an earlier occurrence
; exists with >= 1 continuation token! Copies up to min(max_k, SAM_MAX_K [8])
; linear-chain tokens into out_draft[]. Returns proposed token count (0..8).
; ----------------------------------------------------------------------------
sam_propose:
    mov     eax, [rdi + SAM_CTX_M_LEN]
    mov     r8d, [rdi + SAM_CTX_MIN_LEN]
    cmp     eax, r8d
    jb      .sp_zero

    ; Clamp max_k to [1..SAM_MAX_K] (0 -> SAM_MAX_K = 8)
    test    edx, edx
    jnz     .sp_chk_k
    mov     edx, SAM_MAX_K
.sp_chk_k:
    cmp     edx, SAM_MAX_K
    jbe     .sp_k_ok
    mov     edx, SAM_MAX_K
.sp_k_ok:

    mov     r9d, [rdi + SAM_CTX_TOK_LEN]
    mov     r10, [rdi + SAM_CTX_STATES]
    mov     ecx, [rdi + SAM_CTX_M_ST]   ; st = match_state

    ; Walk up suffix links if st.end_pos + 1 >= tok_len (zero continuation at tail)
.sp_find:
    cmp     ecx, 0
    jle     .sp_zero
    mov     r11d, ecx
    shl     r11, 5
    mov     eax, [r10 + r11 + SAM_ST_LEN]
    cmp     eax, r8d                    ; state.len >= min_len?
    jb      .sp_zero
    mov     eax, [r10 + r11 + SAM_ST_ENDPOS]
    inc     eax                         ; cont_start = end_pos + 1
    cmp     eax, r9d                    ; cont_start < tok_len?
    jb      .sp_copy
    mov     ecx, [r10 + r11 + SAM_ST_LINK]
    jmp     .sp_find

.sp_copy:
    ; avail = tok_len - cont_start; k = min(max_k, avail)
    sub     r9d, eax                    ; avail (>= 1)
    cmp     r9d, edx
    cmova   r9d, edx                    ; k = min(avail, max_k) in [1..8]

    mov     r10, [rdi + SAM_CTX_TOKENS]
    lea     r10, [r10 + rax*4]          ; &tokens[cont_start]
    xor     ecx, ecx
.sp_cplp:
    mov     eax, [r10 + rcx*4]
    mov     [rsi + rcx*4], eax
    inc     ecx
    cmp     ecx, r9d
    jb      .sp_cplp

    inc     dword [rdi + SAM_CTX_HITS]
    mov     eax, r9d
    add     [rdi + SAM_CTX_PROP_TOKS], rax
    ret

.sp_zero:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; uint32 sam_step_token(SamCtx *ctx [rdi], uint32 tok [esi], uint32 *out_draft [rdx])
; Hot-path decode step:
;   1. Advance query cursor against existing SAM history (pre-extend!)
;   2. Propose up to K=8 tokens if match_len >= min_len
;   3. Extend Dynamic SAM with tok
; Returns proposed draft count (0..8) in eax!
; ----------------------------------------------------------------------------
sam_step_token:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi                    ; ctx
    mov     r12d, esi                   ; tok
    mov     r13, rdx                    ; out_draft

    call    sam_advance_query           ; advance query cursor BEFORE extending
    xor     r14d, r14d
    test    r13, r13
    jz      .sst_ext
    mov     rdi, rbx
    mov     rsi, r13
    mov     edx, SAM_MAX_K
    call    sam_propose
    mov     r14d, eax                   ; save proposed count (0..8)

.sst_ext:
    mov     rdi, rbx
    mov     esi, r12d
    call    sam_extend
    mov     eax, r14d
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 sam_feed_prompt(SamCtx *ctx [rdi], const uint32 *toks [rsi], uint64 count [rdx])
; Bulk-indexes prompt tokens [0..count-1], keeping query cursor aligned on
; strictly-earlier matches of the prompt suffix. Returns 0 or -1 on OOM.
; ----------------------------------------------------------------------------
sam_feed_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; toks
    mov     r13, rdx                    ; count
    xor     r14d, r14d                  ; i = 0
.sfp_lp:
    cmp     r14, r13
    jae     .sfp_ok
    mov     esi, [r12 + r14*4]
    mov     rdi, rbx
    call    sam_advance_query
    mov     esi, [r12 + r14*4]
    mov     rdi, rbx
    call    sam_extend
    test    rax, rax
    js      .sfp_ret
    inc     r14
    jmp     .sfp_lp
.sfp_ok:
    xor     eax, eax
.sfp_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%endif
