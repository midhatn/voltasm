; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; serving_safety.inc - Pure x86-64 NASM Multi-Agent Serving Safety &
;   In-Flight Prefill Coalescing Primitives (zero libc, raw Linux syscalls)
;
; Subsystems:
;   1. /proc/meminfo parser & host-RAM startup admission (SYS_openat/read/close)
;   2. Smart VRAM-overflow auto --embed-host threshold policy
;   3. --pc-evict-only & --pc-min-tokens prefix-cache dump policy gate
;   4. Typed context_over_budget OpenAI HTTP 400 Bad Request JSON emitter
;   5. Bounded in-flight prefill coalescing state machine (max_holds=16,
;      30 s timeout, anti-rehold ring, divergence checkpoint plan, disconnect
;      pruning, multimodal bypass)
;
; Standalone-includable in CPU unit test harnesses with zero GPU dependencies.
; Calling convention: Linux x86-64 System V AMD64 ABI (16-byte stack aligned).
; ============================================================================
%ifndef SERVING_SAFETY_INC
%define SERVING_SAFETY_INC

; --- Raw Linux x86-64 syscall numbers ---
%ifndef SYS_read
%define SYS_read                0
%endif
%ifndef SYS_close
%define SYS_close               3
%endif
%ifndef SYS_openat
%define SYS_openat              257
%endif
%ifndef AT_FDCWD
%define AT_FDCWD                -100
%endif
%ifndef O_RDONLY
%define O_RDONLY                0
%endif
%ifndef SS_EINTR
%define SS_EINTR                4
%endif

; --- Admission & Auto --embed-host Defaults ---
%define SS_DEF_HOST_RESERVE_MIB 1536
%define SS_DEF_VRAM_MARGIN_MIB  512
%define SS_DEF_EMBD_HOST_MIB    1384        ; ~1.35 GiB pinned host RAM default
%define SS_MIN_VALID_VRAM_MIB   4096        ; guard against small unresized PCIe BAR1

%define AUTO_EMBD_SKIP_LOW_RAM  -1
%define AUTO_EMBD_OFF           0
%define AUTO_EMBD_ON_AUTO       1
%define AUTO_EMBD_ON_EXPLICIT   2

; --- AutoEmbedParams Struct (64 bytes) ---
%define AEP_WEIGHTS_MIB         0           ; u64 per-GPU weight slabs incl. token_embd
%define AEP_KV_POOL_MIB         8           ; u64 per-GPU KV pool slabs
%define AEP_SCRATCH_MIB         16          ; u64 per-GPU fixed runtime scratch + drafter
%define AEP_VRAM_TOTAL_MIB      24          ; u64 min(GPU0, GPU1) total VRAM in MiB
%define AEP_VRAM_MARGIN_MIB     32          ; u64 headroom margin in MiB (0 -> 512)
%define AEP_HOST_AVAIL_MIB      40          ; u64 /proc/meminfo available RAM in MiB
%define AEP_HOST_RESERVE_MIB    48          ; u64 host RAM reserve + committed in MiB
%define AEP_EMBD_HOST_MIB       56          ; u32 pinned RAM required for token_embd (0 -> 1384)
%define AEP_EXPLICIT_MODE       60          ; i32 0=auto, >0=explicit on, <0=explicit off
%define AEP_SIZE                64

; --- Prefix-Cache Evict-Only Policy Constants ---
%define PC_WHY_RELEASE          0
%define PC_WHY_EVICT            1
%define PC_WHY_COALESCE         2
%define PC_DEF_MIN_TOKENS       1024

; --- In-Flight Prefill Coalescing Constants ---
%define COAL_MAX_HOLDS          16
%define COAL_MAX_CKPTS          16
%define COAL_READY_CAP          64
%define COAL_READY_MASK         63
%define COAL_UNHELD_CAP         32
%define COAL_UNHELD_MASK        31
%define COAL_MIN_SHARED         1024
%define COAL_TIMEOUT_NS         30000000000 ; 30 seconds in nanoseconds
%define COAL_PAYLOAD_BYTES      160         ; matches HREQ_SIZE (160 B)

%define COAL_HELD               1
%define COAL_BYPASS_NO_ACTIVE   0
%define COAL_BYPASS_MULTIMODAL  -1
%define COAL_BYPASS_SHORT       -2
%define COAL_BYPASS_CACHED      -3
%define COAL_BYPASS_PASSED      -4
%define COAL_BYPASS_UNHELD      -5
%define COAL_BYPASS_FULL        -6
%define COAL_BYPASS_SALT        -7
%define COAL_BYPASS_INVALID     -8

%define COAL_WAKE_DIRECT        0
%define COAL_WAKE_CKPT          1
%define COAL_WAKE_TIMEOUT       2
%define COAL_WAKE_PREFILL_END   3

; --- CoalHoldSlot Struct (192 bytes) ---
%define CHOLD_ACTIVE            0           ; u32 (0=free, 1=held)
%define CHOLD_CONN_IDX          4           ; u32
%define CHOLD_CONN_GEN          8           ; u32
%define CHOLD_REQ_ID            12          ; u32
%define CHOLD_TARGET_L          16          ; u32
%define CHOLD_PAD0              20          ; u32
%define CHOLD_START_NS          24          ; u64
%define CHOLD_PAYLOAD           32          ; u8[160]
%define CHOLD_SIZE              192

; --- CoalReadySlot Struct (176 bytes) ---
%define CRDY_CONN_IDX           0           ; u32
%define CRDY_CONN_GEN           4           ; u32
%define CRDY_REQ_ID             8           ; u32
%define CRDY_WAKE_REASON        12          ; u32
%define CRDY_PAYLOAD            16          ; u8[160]
%define CRDY_SIZE               176

; --- CoalUnheldEntry Struct (16 bytes) ---
%define CUNH_CONN_IDX           0           ; u32
%define CUNH_CONN_GEN           4           ; u32
%define CUNH_REQ_ID             8           ; u32
%define CUNH_VALID              12          ; u32
%define CUNH_SIZE               16

; --- CoalTryParams Struct (64 bytes) ---
%define CTRY_CONN_IDX           0           ; u32
%define CTRY_CONN_GEN           4           ; u32
%define CTRY_REQ_ID             8           ; u32
%define CTRY_TOK_LEN            12          ; u32
%define CTRY_TOKS_PTR           16          ; u64
%define CTRY_NS_SALT            24          ; u64
%define CTRY_HAVE_CACHED        32          ; u32
%define CTRY_IS_MULTIMODAL      36          ; u32
%define CTRY_NOW_NS             40          ; u64
%define CTRY_PAYLOAD_PTR        48          ; u64 (NULL or ptr to 160B payload)
%define CTRY_OUT_TARGET_L       56          ; u32 (written on return)
%define CTRY_PAD0               60          ; u32
%define CTRY_SIZE               64

; --- CoalCtx Struct (15040 bytes, 64B-aligned size) ---
%define CCTX_ACTIVE             0           ; u32
%define CCTX_LEADER_LEN         4           ; u32
%define CCTX_LEADER_POS         8           ; u32
%define CCTX_MIN_SHARED         12          ; u32
%define CCTX_LEADER_TOKS        16          ; u64
%define CCTX_LEADER_SALT        24          ; u64
%define CCTX_TIMEOUT_NS         32          ; u64
%define CCTX_HOLD_COUNT         40          ; u32
%define CCTX_CKPT_COUNT         44          ; u32
%define CCTX_READY_HEAD         48          ; u32
%define CCTX_READY_TAIL         52          ; u32
%define CCTX_UNHELD_HEAD        56          ; u32
%define CCTX_PAD0               60          ; u32
%define CCTX_STAT_HELD          64          ; u64
%define CCTX_STAT_WOKEN_CKPT    72          ; u64
%define CCTX_STAT_TIMED_OUT     80          ; u64
%define CCTX_STAT_DROPPED_DISC  88          ; u64
%define CCTX_STAT_BYPASSED      96          ; u64
%define CCTX_STAT_CKPTS_SAVED   104         ; u64
%define CCTX_STAT_WOKEN_END     112         ; u64
%define CCTX_STAT_READY_DROPPED 120         ; u64
%define CCTX_CKPTS              128         ; u32[16] (64 B)
%define CCTX_HOLDS              192         ; CoalHoldSlot[16] (3072 B)
%define CCTX_UNHELD             3264        ; CoalUnheldEntry[32] (512 B)
%define CCTX_READY              3776        ; CoalReadySlot[64] (11264 B)
%define CCTX_SIZE               15040

%ifdef SERVING_SAFETY_EXPORT
global meminfo_parse_buf, meminfo_read_avail_mib, mem_admit_host_mib
global mem_should_auto_embed_host, pc_evict_policy_should_dump
global http_format_ctx_over_budget_json, http_format_ctx_over_budget_resp
global coal_common_prefix_len, coal_init, coal_begin_prefill, coal_advance_prefill
global coal_unheld_add, coal_unheld_contains, coal_push_ready, coal_pop_ready
global coal_try_hold, coal_next_ckpt, coal_on_ckpt_saved, coal_poll_holds
global coal_cancel_conn, coal_end_prefill
%endif

section .rodata
align 8
ss_proc_meminfo:    db "/proc/meminfo", 0
ss_k_memavail:      db "MemAvailable:", 0
ss_k_memfree:       db "MemFree:", 0
ss_k_cached:        db "Cached:", 0
ss_k_buffers:       db "Buffers:", 0

ss_def_param:       db "messages", 0
ss_hex_digits:      db "0123456789abcdef"

ss_cob_j1:          db '{"error":{"message":"prompt exceeds context budget (prompt_tokens=', 0
ss_cob_j2:          db ', max_context_tokens=', 0
ss_cob_j3:          db ', excess_tokens=', 0
ss_cob_j4:          db ', active_slots=', 0
ss_cob_j5:          db ')","type":"context_over_budget","param":"', 0
ss_cob_j6:          db '","code":"context_length_exceeded","prompt_tokens":', 0
ss_cob_j7:          db ',"max_context_tokens":', 0
ss_cob_j8:          db ',"excess_tokens":', 0
ss_cob_j9:          db ',"active_slots":', 0
ss_cob_j10:         db '}}', 0

ss_cob_h1:          db "HTTP/1.1 400 Bad Request", 13, 10
                    db "Content-Type: application/json", 13, 10
                    db "Access-Control-Allow-Origin: *", 13, 10
                    db "Connection: close", 13, 10
                    db "Content-Length: ", 0
ss_cob_h2:          db 13, 10, 13, 10, 0

section .text

; ============================================================================
; Internal Helpers (pure CPU, no external symbols)
; ============================================================================

; _ss_sat_add_u64(rdi = a, rsi = b) -> rax = min(a + b, UINT64_MAX)
_ss_sat_add_u64:
    mov     rax, rdi
    add     rax, rsi
    jnc     .ok
    mov     rax, -1
.ok:
    ret

; _ss_starts_with(rdi = line_s, rsi = line_e, rdx = prefix_cstr, rcx = prefix_len) -> eax (1/0)
_ss_starts_with:
    mov     rax, rsi
    sub     rax, rdi
    cmp     rax, rcx
    jb      .no
    xor     r8d, r8d
.lp:
    cmp     r8, rcx
    jae     .yes
    mov     al, [rdi + r8]
    cmp     al, [rdx + r8]
    jne     .no
    inc     r8
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; _ss_parse_kib_val(rdi = p, rsi = line_e, rdx = out_u64) -> eax (1 valid, 0 malformed)
; Parses optional spaces/tabs, >=1 ASCII decimal digits (overflow-saturated to UINT64_MAX),
; optional trailing spaces/tabs and optional "kB" (case-insensitive) + trailing spaces/tabs.
_ss_parse_kib_val:
    push    rbx
    mov     r9, rdx                         ; out_u64
    mov     rbx, rdi                        ; cursor
.sp_lead:
    cmp     rbx, rsi
    jae     .bad
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .sp_lead_n
    cmp     al, 9
    je      .sp_lead_n
    jmp     .dig0
.sp_lead_n:
    inc     rbx
    jmp     .sp_lead

.dig0:
    xor     rax, rax                        ; accumulator
    xor     ecx, ecx                        ; digit count
    xor     r10d, r10d                      ; saturated flag
    mov     r11d, 10
.dlp:
    cmp     rbx, rsi
    jae     .dend
    movzx   r8d, byte [rbx]
    sub     r8d, '0'
    cmp     r8d, 9
    ja      .dend
    inc     ecx
    inc     rbx
    test    r10d, r10d
    jnz     .dlp
    mul     r11                             ; rdx:rax = rax * 10
    test    rdx, rdx
    jnz     .sat
    add     rax, r8
    jc      .sat
    jmp     .dlp
.sat:
    mov     rax, -1
    mov     r10d, 1
    jmp     .dlp

.dend:
    test    ecx, ecx
    jz      .bad
    mov     r10, rax                        ; save parsed u64
    cmp     rbx, rsi
    jae     .ok
    ; Must be separated from optional unit by space or tab
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws2
    cmp     al, 9
    jne     .bad
.ws2:
    cmp     rbx, rsi
    jae     .ok
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws2_n
    cmp     al, 9
    je      .ws2_n
    jmp     .unit
.ws2_n:
    inc     rbx
    jmp     .ws2

.unit:
    ; Accept only "kB" (case-insensitive) followed by optional spaces/tabs to line_e
    lea     rax, [rbx + 2]
    cmp     rax, rsi
    ja      .bad
    movzx   eax, byte [rbx]
    or      al, 0x20
    cmp     al, 'k'
    jne     .bad
    movzx   eax, byte [rbx + 1]
    or      al, 0x20
    cmp     al, 'b'
    jne     .bad
    add     rbx, 2
.ws3:
    cmp     rbx, rsi
    jae     .ok
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws3_n
    cmp     al, 9
    jne     .bad
.ws3_n:
    inc     rbx
    jmp     .ws3

.ok:
    mov     [r9], r10
    mov     eax, 1
    pop     rbx
    ret
.bad:
    xor     eax, eax
    pop     rbx
    ret

; _ss_copy_bytes(rdi = dst, rsi = src, rdx = nbytes)
_ss_copy_bytes:
    test    rdx, rdx
    jz      .dn
    cld
    mov     rcx, rdx
    rep     movsb
.dn:
    ret

; ============================================================================
; 1. /proc/meminfo Parser & Host-RAM Startup Admission
; ============================================================================

; i32 meminfo_parse_buf(const char *buf [rdi], u64 len [rsi], u64 *out_avail_kib [rdx])
;   -> eax = 0 on success, -1 if invalid or no usable fields
; Uses MemAvailable: when present; otherwise falls back to MemFree: + Cached: + Buffers:.
meminfo_parse_buf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; 6 pushes + ret = 56B; sub rsp, 56 -> 112B (16B aligned!)
    ; [0]=avail_kib, [8]=free_kib, [16]=cached_kib, [24]=buffers_kib,
    ; [32]=flags (bit0=avail, bit1=free, bit2=cached, bit3=buffers), [40]=tmp_u64, [48]=out_ptr
    sub     rsp, 56

    test    rdx, rdx
    jz      .mp_err
    mov     qword [rdx], 0
    test    rdi, rdi
    jz      .mp_err
    test    rsi, rsi
    jz      .mp_err

    mov     [rsp + 48], rdx
    xor     eax, eax
    mov     [rsp + 0], rax
    mov     [rsp + 8], rax
    mov     [rsp + 16], rax
    mov     [rsp + 24], rax
    mov     [rsp + 32], eax

    mov     r12, rdi                        ; cur
    lea     r13, [rdi + rsi]                ; buf_end

.mp_line:
    cmp     r12, r13
    jae     .mp_fin
    mov     r14, r12                        ; line_s
    mov     r15, r12
.mp_eol:
    cmp     r15, r13
    jae     .mp_got_eol
    cmp     byte [r15], 10
    je      .mp_got_nl
    inc     r15
    jmp     .mp_eol
.mp_got_nl:
    lea     r12, [r15 + 1]                  ; next line start
    jmp     .mp_strip_cr
.mp_got_eol:
    mov     r12, r13
.mp_strip_cr:
    mov     rbp, r15                        ; line_e
    cmp     rbp, r14
    jbe     .mp_line
    cmp     byte [rbp - 1], 13
    jne     .mp_chk_avail
    dec     rbp

.mp_chk_avail:
    test    dword [rsp + 32], 1
    jnz     .mp_chk_free
    mov     rdi, r14
    mov     rsi, rbp
    lea     rdx, [rel ss_k_memavail]
    mov     ecx, 13
    call    _ss_starts_with
    test    eax, eax
    jz      .mp_chk_free
    lea     rdi, [r14 + 13]
    mov     rsi, rbp
    lea     rdx, [rsp + 40]
    call    _ss_parse_kib_val
    test    eax, eax
    jz      .mp_line
    mov     rax, [rsp + 40]
    mov     [rsp + 0], rax
    or      dword [rsp + 32], 1
    jmp     .mp_line

.mp_chk_free:
    test    dword [rsp + 32], 2
    jnz     .mp_chk_cached
    mov     rdi, r14
    mov     rsi, rbp
    lea     rdx, [rel ss_k_memfree]
    mov     ecx, 8
    call    _ss_starts_with
    test    eax, eax
    jz      .mp_chk_cached
    lea     rdi, [r14 + 8]
    mov     rsi, rbp
    lea     rdx, [rsp + 40]
    call    _ss_parse_kib_val
    test    eax, eax
    jz      .mp_line
    mov     rax, [rsp + 40]
    mov     [rsp + 8], rax
    or      dword [rsp + 32], 2
    jmp     .mp_line

.mp_chk_cached:
    test    dword [rsp + 32], 4
    jnz     .mp_chk_buf
    mov     rdi, r14
    mov     rsi, rbp
    lea     rdx, [rel ss_k_cached]
    mov     ecx, 7
    call    _ss_starts_with
    test    eax, eax
    jz      .mp_chk_buf
    lea     rdi, [r14 + 7]
    mov     rsi, rbp
    lea     rdx, [rsp + 40]
    call    _ss_parse_kib_val
    test    eax, eax
    jz      .mp_line
    mov     rax, [rsp + 40]
    mov     [rsp + 16], rax
    or      dword [rsp + 32], 4
    jmp     .mp_line

.mp_chk_buf:
    test    dword [rsp + 32], 8
    jnz     .mp_line
    mov     rdi, r14
    mov     rsi, rbp
    lea     rdx, [rel ss_k_buffers]
    mov     ecx, 8
    call    _ss_starts_with
    test    eax, eax
    jz      .mp_line
    lea     rdi, [r14 + 8]
    mov     rsi, rbp
    lea     rdx, [rsp + 40]
    call    _ss_parse_kib_val
    test    eax, eax
    jz      .mp_line
    mov     rax, [rsp + 40]
    mov     [rsp + 24], rax
    or      dword [rsp + 32], 8
    jmp     .mp_line

.mp_fin:
    mov     ecx, [rsp + 32]
    test    ecx, 1
    jz      .mp_fb
    mov     rax, [rsp + 0]
    jmp     .mp_ok
.mp_fb:
    test    ecx, 2
    jz      .mp_err
    mov     rdi, [rsp + 8]
    mov     rsi, [rsp + 16]
    call    _ss_sat_add_u64
    mov     rdi, rax
    mov     rsi, [rsp + 24]
    call    _ss_sat_add_u64
.mp_ok:
    mov     rdx, [rsp + 48]
    mov     [rdx], rax
    xor     eax, eax
    jmp     .mp_ret
.mp_err:
    mov     eax, -1
.mp_ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; i32 meminfo_read_avail_mib(const char *path_or_null [rdi], u64 *out_avail_mib [rsi])
;   -> eax = 0 on success, -1 on syscall or parse error
meminfo_read_avail_mib:
    push    rbx
    push    r12
    push    r13
    ; 3 pushes + ret = 32B (16B aligned); sub rsp, 4112 -> 4096B buf + 16B scratch (16B aligned!)
    sub     rsp, 4112

    test    rsi, rsi
    jz      .mr_err
    mov     qword [rsi], 0
    mov     r12, rsi                        ; out_avail_mib
    test    rdi, rdi
    jnz     .mr_path_ok
    lea     rdi, [rel ss_proc_meminfo]
.mr_path_ok:
    mov     r13, rdi                        ; path

.mr_open:
    mov     eax, SYS_openat
    mov     rdi, AT_FDCWD
    mov     rsi, r13
    mov     edx, O_RDONLY
    xor     r10d, r10d
    syscall
    cmp     rax, -SS_EINTR
    je      .mr_open
    test    rax, rax
    js      .mr_err
    mov     ebx, eax                        ; fd

    xor     r13d, r13d                      ; total bytes read
.mr_rd:
    cmp     r13, 4096
    jae     .mr_close
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [rsp + 16 + r13]
    mov     edx, 4096
    sub     rdx, r13
    syscall
    cmp     rax, -SS_EINTR
    je      .mr_rd
    test    rax, rax
    js      .mr_rd_fail
    jz      .mr_close
    add     r13, rax
    jmp     .mr_rd

.mr_rd_fail:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    jmp     .mr_err

.mr_close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall

    lea     rdi, [rsp + 16]
    mov     rsi, r13
    mov     rdx, rsp                        ; &avail_kib
    call    meminfo_parse_buf
    test    eax, eax
    js      .mr_err
    mov     rax, [rsp]
    shr     rax, 10                         ; KiB -> MiB
    mov     [r12], rax
    xor     eax, eax
    jmp     .mr_ret
.mr_err:
    mov     eax, -1
.mr_ret:
    add     rsp, 4112
    pop     r13
    pop     r12
    pop     rbx
    ret

; i32 mem_admit_host_mib(u64 avail_mib [rdi], u64 reserve_mib [rsi], u64 requested_mib [rdx])
;   -> eax = 1 if admitted, 0 if denied (overflow-safe unsigned comparison)
mem_admit_host_mib:
    test    rdx, rdx
    jz      .yes
    cmp     rdi, rsi
    jb      .no
    mov     rax, rdi
    sub     rax, rsi
    cmp     rax, rdx
    jb      .no
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ============================================================================
; 2. Smart VRAM-Overflow Auto --embed-host Threshold Policy
; ============================================================================

; i32 mem_should_auto_embed_host(const AutoEmbedParams *p [rdi])
;   -> eax = AUTO_EMBD_OFF (0), AUTO_EMBD_ON_AUTO (1),
;            AUTO_EMBD_ON_EXPLICIT (2), or AUTO_EMBD_SKIP_LOW_RAM (-1)
mem_should_auto_embed_host:
    test    rdi, rdi
    jz      .off
    mov     eax, [rdi + AEP_EXPLICIT_MODE]
    test    eax, eax
    js      .off                            ; explicit --no-embed-host
    jg      .exp_on                         ; explicit --embed-host

    mov     r8, [rdi + AEP_VRAM_TOTAL_MIB]
    cmp     r8, SS_MIN_VALID_VRAM_MIB
    jb      .off                            ; guard against small unresized BAR1 (<4 GiB)
    mov     r9, [rdi + AEP_VRAM_MARGIN_MIB]
    test    r9, r9
    jnz     .m_ok
    mov     r9d, SS_DEF_VRAM_MARGIN_MIB
.m_ok:
    cmp     r8, r9
    jbe     .off
    sub     r8, r9                          ; limit = vram_total - margin

    ; est = sat_add(weights, kv_pool, scratch)
    mov     rax, [rdi + AEP_WEIGHTS_MIB]
    add     rax, [rdi + AEP_KV_POOL_MIB]
    jnc     .a1
    mov     rax, -1
.a1:
    add     rax, [rdi + AEP_SCRATCH_MIB]
    jnc     .a2
    mov     rax, -1
.a2:
    cmp     rax, r8
    jbe     .off                            ; fits VRAM with margin -> stay resident on GPU!

    ; VRAM overflows -> check host RAM admission before enabling
    mov     edx, [rdi + AEP_EMBD_HOST_MIB]
    test    edx, edx
    jnz     .e_ok
    mov     edx, SS_DEF_EMBD_HOST_MIB
.e_ok:
    mov     rsi, [rdi + AEP_HOST_RESERVE_MIB]
    mov     rdi, [rdi + AEP_HOST_AVAIL_MIB]
    sub     rsp, 8
    call    mem_admit_host_mib
    add     rsp, 8
    test    eax, eax
    jz      .low_ram
    mov     eax, AUTO_EMBD_ON_AUTO
    ret
.low_ram:
    mov     eax, AUTO_EMBD_SKIP_LOW_RAM
    ret
.exp_on:
    mov     eax, AUTO_EMBD_ON_EXPLICIT
    ret
.off:
    xor     eax, eax
    ret

; ============================================================================
; 3. --pc-evict-only & --pc-min-tokens Prefix-Cache Dump Policy Gate
; ============================================================================

; i32 pc_evict_policy_should_dump(u32 evict_only [edi], u32 reason [esi],
;                                 u32 held_toks [edx], u32 min_tokens [ecx],
;                                 u32 common_prefix [r8d]) -> eax (1=dump, 0=skip)
pc_evict_policy_should_dump:
    test    edx, edx
    jz      .skip
    cmp     esi, PC_WHY_COALESCE
    je      .dump
    test    edi, edi
    jnz     .evict_only_on
    ; Default mode (evict_only == 0): preserve 100% existing release-dump behavior
    cmp     esi, PC_WHY_RELEASE
    je      .dump
    jmp     .skip
.evict_only_on:
    cmp     esi, PC_WHY_EVICT
    jne     .skip                           ; skip PC_WHY_RELEASE -> 0 ms/turn DMA tax
    cmp     r8d, edx
    jae     .skip                           ; extending in-place (not diverging) -> skip
    cmp     edx, ecx
    jb      .skip                           ; held < pc_min_tokens -> skip
.dump:
    mov     eax, 1
    ret
.skip:
    xor     eax, eax
    ret

; ============================================================================
; 4. Typed context_over_budget OpenAI HTTP 400 JSON Emitter
; ============================================================================

; Internal BufWriter helpers using r12=cur, r13=end, r14d=overflow_flag
_ss_bw_ch:
    cmp     r12, r13
    jae     .ovf
    mov     [r12], al
    inc     r12
    ret
.ovf:
    mov     r14d, 1
    ret

_ss_bw_cstr:
    ; rsi = NUL-terminated string
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .dn
    cmp     r12, r13
    jae     .ovf
    mov     [r12], al
    inc     r12
    inc     rsi
    jmp     .lp
.ovf:
    mov     r14d, 1
.dn:
    ret

_ss_bw_raw:
    ; rsi = ptr, rdx = len
    xor     ecx, ecx
.lp:
    cmp     rcx, rdx
    jae     .dn
    cmp     r12, r13
    jae     .ovf
    mov     al, [rsi + rcx]
    mov     [r12], al
    inc     r12
    inc     rcx
    jmp     .lp
.ovf:
    mov     r14d, 1
.dn:
    ret

_ss_bw_u64:
    ; rdi = u64 value
    sub     rsp, 32
    mov     rax, rdi
    xor     ecx, ecx
    mov     r8d, 10
.dlp:
    xor     edx, edx
    div     r8
    add     dl, '0'
    mov     [rsp + rcx], dl
    inc     ecx
    test    rax, rax
    jnz     .dlp
.olp:
    dec     ecx
    cmp     r12, r13
    jae     .ovf
    mov     al, [rsp + rcx]
    mov     [r12], al
    inc     r12
    test    ecx, ecx
    jnz     .olp
    add     rsp, 32
    ret
.ovf:
    mov     r14d, 1
    add     rsp, 32
    ret

_ss_bw_jesc_cstr:
    ; rsi = NUL-terminated string, RFC-8259 strict escaping
    push    rbx
    lea     rbx, [rel ss_hex_digits]
.lp:
    movzx   eax, byte [rsi]
    test    al, al
    jz      .dn
    inc     rsi
    cmp     al, '"'
    je      .eq
    cmp     al, '\'
    je      .ebs
    cmp     al, 10
    je      .enl
    cmp     al, 13
    je      .ecr
    cmp     al, 9
    je      .etb
    cmp     al, 8
    je      .ebsp
    cmp     al, 12
    je      .eff
    cmp     al, 0x20
    jb      .ectrl
    call    _ss_bw_ch
    jmp     .lp
.eq:
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, '"'
    call    _ss_bw_ch
    jmp     .lp
.ebs:
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, '\'
    call    _ss_bw_ch
    jmp     .lp
.enl:
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, 'n'
    call    _ss_bw_ch
    jmp     .lp
.ecr:
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, 'r'
    call    _ss_bw_ch
    jmp     .lp
.etb:
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, 't'
    call    _ss_bw_ch
    jmp     .lp
.ebsp:
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, 'b'
    call    _ss_bw_ch
    jmp     .lp
.eff:
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, 'f'
    call    _ss_bw_ch
    jmp     .lp
.ectrl:
    mov     edx, eax
    mov     al, '\'
    call    _ss_bw_ch
    mov     al, 'u'
    call    _ss_bw_ch
    mov     al, '0'
    call    _ss_bw_ch
    mov     al, '0'
    call    _ss_bw_ch
    mov     ecx, edx
    shr     ecx, 4
    and     ecx, 0xF
    mov     al, [rbx + rcx]
    call    _ss_bw_ch
    mov     ecx, edx
    and     ecx, 0xF
    mov     al, [rbx + rcx]
    call    _ss_bw_ch
    jmp     .lp
.dn:
    pop     rbx
    ret

; i64 http_format_ctx_over_budget_json(char *dst [rdi], u64 cap [rsi],
;                                      u64 prompt_tokens [rdx], u64 max_context_tokens [rcx],
;                                      u32 active_slots [r8d], const char *param_or_null [r9])
;   -> rax = bytes written (>0) or -1 on invalid arg / insufficient cap
http_format_ctx_over_budget_json:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; 6 pushes + ret = 56B; sub rsp, 40 -> 96B (16B aligned!)
    ; [0]=dst, [8]=prompt, [16]=max_ctx, [24]=excess, [32]=active_slots, [40] N/A -> use r15 for param
    sub     rsp, 40

    test    rdi, rdi
    jz      .err
    test    rsi, rsi
    jz      .err

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx
    xor     eax, eax
    cmp     rdx, rcx
    jbe     .ex_ok
    mov     rax, rdx
    sub     rax, rcx
.ex_ok:
    mov     [rsp + 24], rax
    mov     eax, r8d
    mov     [rsp + 32], rax
    mov     r15, r9
    test    r15, r15
    jnz     .pm_ok
    lea     r15, [rel ss_def_param]
.pm_ok:
    mov     r12, rdi
    lea     r13, [rdi + rsi]
    xor     r14d, r14d

    lea     rsi, [rel ss_cob_j1]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 8]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j2]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 16]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j3]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 24]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j4]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 32]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j5]
    call    _ss_bw_cstr
    mov     rsi, r15
    call    _ss_bw_jesc_cstr
    lea     rsi, [rel ss_cob_j6]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 8]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j7]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 16]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j8]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 24]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j9]
    call    _ss_bw_cstr
    mov     rdi, [rsp + 32]
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_j10]
    call    _ss_bw_cstr

    test    r14d, r14d
    jnz     .err
    mov     rax, r12
    sub     rax, [rsp + 0]
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; i64 http_format_ctx_over_budget_resp(char *dst [rdi], u64 cap [rsi],
;                                      u64 prompt_tokens [rdx], u64 max_context_tokens [rcx],
;                                      u32 active_slots [r8d], const char *param_or_null [r9])
;   -> rax = total HTTP/1.1 400 response bytes or -1 on error / cap too small
http_format_ctx_over_budget_resp:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; 5 pushes + ret = 48B (16B aligned); sub rsp, 1040 -> 1024B body + 16B save (16B aligned!)
    sub     rsp, 1040

    test    rdi, rdi
    jz      .err
    test    rsi, rsi
    jz      .err
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi

    lea     rdi, [rsp + 16]
    mov     esi, 1024
    ; rdx, rcx, r8d, r9 already match caller args!
    call    http_format_ctx_over_budget_json
    test    rax, rax
    js      .err
    mov     r15, rax                        ; body_len

    mov     r12, [rsp + 0]
    mov     r13, r12
    add     r13, [rsp + 8]
    xor     r14d, r14d

    lea     rsi, [rel ss_cob_h1]
    call    _ss_bw_cstr
    mov     rdi, r15
    call    _ss_bw_u64
    lea     rsi, [rel ss_cob_h2]
    call    _ss_bw_cstr
    lea     rsi, [rsp + 16]
    mov     rdx, r15
    call    _ss_bw_raw

    test    r14d, r14d
    jnz     .err
    mov     rax, r12
    sub     rax, [rsp + 0]
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 1040
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 5. In-Flight Prefill Coalescing State Machine
; ============================================================================

; u32 coal_common_prefix_len(const u32 *a [rdi], u32 a_len [esi],
;                            const u32 *b [rdx], u32 b_len [ecx]) -> eax
coal_common_prefix_len:
    xor     eax, eax
    test    rdi, rdi
    jz      .dn
    test    rdx, rdx
    jz      .dn
    cmp     esi, ecx
    cmova   esi, ecx                        ; min_len in esi
    test    esi, esi
    jz      .dn
.lp:
    cmp     eax, esi
    jae     .dn
    mov     r8d, [rdi + rax*4]
    cmp     r8d, [rdx + rax*4]
    jne     .dn
    inc     eax
    jmp     .lp
.dn:
    ret

; void coal_init(CoalCtx *ctx [rdi], u32 min_shared_or_0 [esi], u64 timeout_ns_or_0 [rdx])
coal_init:
    test    rdi, rdi
    jz      .dn
    push    rdi
    cld
    xor     eax, eax
    mov     ecx, CCTX_SIZE / 8
    rep     stosq
    pop     rdi
    test    esi, esi
    jnz     .ms_ok
    mov     esi, COAL_MIN_SHARED
.ms_ok:
    mov     [rdi + CCTX_MIN_SHARED], esi
    test    rdx, rdx
    jnz     .to_ok
    mov     rdx, COAL_TIMEOUT_NS
.to_ok:
    mov     [rdi + CCTX_TIMEOUT_NS], rdx
.dn:
    ret

; void coal_begin_prefill(CoalCtx *ctx [rdi], const u32 *leader_toks [rsi],
;                         u32 leader_len [edx], u32 start_pos [ecx], u64 ns_salt [r8])
coal_begin_prefill:
    test    rdi, rdi
    jz      .dn
    test    rsi, rsi
    jz      .clr
    test    edx, edx
    jz      .clr
    mov     [rdi + CCTX_LEADER_TOKS], rsi
    mov     [rdi + CCTX_LEADER_LEN], edx
    mov     [rdi + CCTX_LEADER_POS], ecx
    mov     [rdi + CCTX_LEADER_SALT], r8
    mov     dword [rdi + CCTX_CKPT_COUNT], 0
    mov     dword [rdi + CCTX_ACTIVE], 1
    ret
.clr:
    mov     dword [rdi + CCTX_ACTIVE], 0
    mov     dword [rdi + CCTX_CKPT_COUNT], 0
.dn:
    ret

; void coal_advance_prefill(CoalCtx *ctx [rdi], u32 new_pos [esi])
coal_advance_prefill:
    test    rdi, rdi
    jz      .dn
    mov     [rdi + CCTX_LEADER_POS], esi
.dn:
    ret

; void coal_unheld_add(CoalCtx *ctx [rdi], u32 conn_idx [esi], u32 conn_gen [edx], u32 req_id [ecx])
coal_unheld_add:
    test    rdi, rdi
    jz      .dn
    mov     eax, [rdi + CCTX_UNHELD_HEAD]
    mov     r8d, eax
    and     r8d, COAL_UNHELD_MASK
    inc     eax
    mov     [rdi + CCTX_UNHELD_HEAD], eax
    shl     r8, 4                           ; * 16 (CUNH_SIZE)
    lea     r9, [rdi + CCTX_UNHELD + r8]
    mov     [r9 + CUNH_CONN_IDX], esi
    mov     [r9 + CUNH_CONN_GEN], edx
    mov     [r9 + CUNH_REQ_ID], ecx
    mov     dword [r9 + CUNH_VALID], 1
.dn:
    ret

; i32 coal_unheld_contains(const CoalCtx *ctx [rdi], u32 conn_idx [esi],
;                          u32 conn_gen [edx], u32 req_id [ecx]) -> eax (1/0)
coal_unheld_contains:
    xor     eax, eax
    test    rdi, rdi
    jz      .dn
    lea     r8, [rdi + CCTX_UNHELD]
    xor     r9d, r9d
.lp:
    cmp     r9d, COAL_UNHELD_CAP
    jae     .dn
    cmp     dword [r8 + CUNH_VALID], 0
    je      .nx
    cmp     [r8 + CUNH_CONN_IDX], esi
    jne     .nx
    cmp     [r8 + CUNH_CONN_GEN], edx
    jne     .nx
    cmp     [r8 + CUNH_REQ_ID], ecx
    jne     .nx
    mov     eax, 1
    ret
.nx:
    add     r8, CUNH_SIZE
    inc     r9d
    jmp     .lp
.dn:
    ret

; i32 coal_push_ready(CoalCtx *ctx [rdi], u32 conn_idx [esi], u32 conn_gen [edx],
;                     u32 req_id [ecx], u32 wake_reason [r8d], const void *payload_or_null [r9])
;   -> eax = 0 ok, -1 full/invalid
coal_push_ready:
    test    rdi, rdi
    jz      .err
    mov     eax, [rdi + CCTX_READY_HEAD]
    mov     r10d, eax
    sub     r10d, [rdi + CCTX_READY_TAIL]
    cmp     r10d, COAL_READY_CAP
    jae     .full
    mov     r10d, eax
    and     r10d, COAL_READY_MASK
    imul    r10, r10, CRDY_SIZE
    lea     r11, [rdi + CCTX_READY + r10]
    mov     [r11 + CRDY_CONN_IDX], esi
    mov     [r11 + CRDY_CONN_GEN], edx
    mov     [r11 + CRDY_REQ_ID], ecx
    mov     [r11 + CRDY_WAKE_REASON], r8d
    inc     eax
    mov     [rdi + CCTX_READY_HEAD], eax
    lea     rdi, [r11 + CRDY_PAYLOAD]
    cld
    test    r9, r9
    jz      .zpay
    mov     rsi, r9
    mov     ecx, COAL_PAYLOAD_BYTES / 8
    rep     movsq
    xor     eax, eax
    ret
.zpay:
    xor     eax, eax
    mov     ecx, COAL_PAYLOAD_BYTES / 8
    rep     stosq
    xor     eax, eax
    ret
.full:
    inc     qword [rdi + CCTX_STAT_READY_DROPPED]
.err:
    mov     eax, -1
    ret

; i32 coal_pop_ready(CoalCtx *ctx [rdi], void *out_payload_or_null [rsi],
;                    u32 *out_meta4_or_null [rdx]) -> eax (1 popped, 0 empty)
; out_meta4 (if non-NULL): {conn_idx, conn_gen, req_id, wake_reason}
coal_pop_ready:
    test    rdi, rdi
    jz      .empty
    mov     eax, [rdi + CCTX_READY_TAIL]
    cmp     eax, [rdi + CCTX_READY_HEAD]
    je      .empty
    mov     r8d, eax
    and     r8d, COAL_READY_MASK
    imul    r8, r8, CRDY_SIZE
    lea     r9, [rdi + CCTX_READY + r8]
    inc     eax
    mov     [rdi + CCTX_READY_TAIL], eax
    test    rdx, rdx
    jz      .no_meta
    mov     ecx, [r9 + CRDY_CONN_IDX]
    mov     [rdx + 0], ecx
    mov     ecx, [r9 + CRDY_CONN_GEN]
    mov     [rdx + 4], ecx
    mov     ecx, [r9 + CRDY_REQ_ID]
    mov     [rdx + 8], ecx
    mov     ecx, [r9 + CRDY_WAKE_REASON]
    mov     [rdx + 12], ecx
.no_meta:
    test    rsi, rsi
    jz      .done
    cld
    mov     rdi, rsi
    lea     rsi, [r9 + CRDY_PAYLOAD]
    mov     ecx, COAL_PAYLOAD_BYTES / 8
    rep     movsq
.done:
    mov     eax, 1
    ret
.empty:
    xor     eax, eax
    ret

; INTERNAL: _ss_coal_insert_ckpt(ctx [rdi], target_l [esi]) -> eax (0 ok/exists, -1 full)
; Maintains strictly ascending deduplicated CCTX_CKPTS[0..ckpt_count-1].
_ss_coal_insert_ckpt:
    mov     ecx, [rdi + CCTX_CKPT_COUNT]
    lea     r8, [rdi + CCTX_CKPTS]
    xor     edx, edx
.find:
    cmp     edx, ecx
    jae     .ins
    mov     eax, [r8 + rdx*4]
    cmp     eax, esi
    je      .ok                             ; already registered -> deduplicate!
    ja      .ins
    inc     edx
    jmp     .find
.ins:
    cmp     ecx, COAL_MAX_CKPTS
    jae     .full
    mov     r9d, ecx
.shft:
    cmp     r9d, edx
    jbe     .put
    mov     eax, [r8 + r9*4 - 4]
    mov     [r8 + r9*4], eax
    dec     r9d
    jmp     .shft
.put:
    mov     [r8 + rdx*4], esi
    inc     ecx
    mov     [rdi + CCTX_CKPT_COUNT], ecx
.ok:
    xor     eax, eax
    ret
.full:
    mov     eax, -1
    ret

; INTERNAL: _ss_coal_prune_ckpts(ctx [rdi])
; Rebuilds CCTX_CKPTS from currently active hold slots (drops orphaned targets!).
_ss_coal_prune_ckpts:
    push    rbx
    push    r12
    sub     rsp, 8                          ; 2 pushes + ret + 8 = 32B (16B aligned!)
    mov     rbx, rdi
    mov     dword [rbx + CCTX_CKPT_COUNT], 0
    xor     r12d, r12d
.lp:
    cmp     r12d, COAL_MAX_HOLDS
    jae     .dn
    imul    rax, r12, CHOLD_SIZE
    lea     rcx, [rbx + CCTX_HOLDS + rax]
    cmp     dword [rcx + CHOLD_ACTIVE], 0
    je      .nx
    mov     rdi, rbx
    mov     esi, [rcx + CHOLD_TARGET_L]
    call    _ss_coal_insert_ckpt
.nx:
    inc     r12d
    jmp     .lp
.dn:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; i32 coal_try_hold(CoalCtx *ctx [rdi], CoalTryParams *p [rsi])
;   -> eax = COAL_HELD (1) or COAL_BYPASS_* (<= 0)
coal_try_hold:
    push    rbx
    push    r12
    push    r13
    ; 3 pushes + ret = 32B (16B aligned!)
    test    rdi, rdi
    jz      .inv
    test    rsi, rsi
    jz      .inv
    mov     rbx, rdi
    mov     r12, rsi
    mov     dword [r12 + CTRY_OUT_TARGET_L], 0

    cmp     dword [r12 + CTRY_IS_MULTIMODAL], 0
    jne     .b_mm
    cmp     dword [rbx + CCTX_ACTIVE], 0
    je      .b_noact
    mov     rax, [r12 + CTRY_NS_SALT]
    cmp     rax, [rbx + CCTX_LEADER_SALT]
    jne     .b_salt
    cmp     qword [r12 + CTRY_TOKS_PTR], 0
    je      .inv
    cmp     dword [r12 + CTRY_TOK_LEN], 2
    jb      .b_short

    ; Anti-rehold ring guard
    mov     rdi, rbx
    mov     esi, [r12 + CTRY_CONN_IDX]
    mov     edx, [r12 + CTRY_CONN_GEN]
    mov     ecx, [r12 + CTRY_REQ_ID]
    call    coal_unheld_contains
    test    eax, eax
    jnz     .b_unheld

    ; Compute shared prefix length l = LCP(leader, follower)
    mov     rdi, [rbx + CCTX_LEADER_TOKS]
    mov     esi, [rbx + CCTX_LEADER_LEN]
    mov     rdx, [r12 + CTRY_TOKS_PTR]
    mov     ecx, [r12 + CTRY_TOK_LEN]
    call    coal_common_prefix_len
    mov     r13d, eax                       ; l
    ; Clamp l <= follower.tok_len - 1 so follower keeps >= 1 suffix token for logits!
    mov     ecx, [r12 + CTRY_TOK_LEN]
    dec     ecx
    cmp     r13d, ecx
    cmova   r13d, ecx
    mov     [r12 + CTRY_OUT_TARGET_L], r13d

    cmp     r13d, [rbx + CCTX_MIN_SHARED]
    jb      .b_short
    cmp     r13d, [r12 + CTRY_HAVE_CACHED]
    jbe     .b_cached
    cmp     r13d, [rbx + CCTX_LEADER_POS]
    jb      .b_passed
    cmp     dword [rbx + CCTX_HOLD_COUNT], COAL_MAX_HOLDS
    jae     .b_full

    ; Find free hold slot
    xor     ecx, ecx
.find_sl:
    cmp     ecx, COAL_MAX_HOLDS
    jae     .b_full
    imul    rax, rcx, CHOLD_SIZE
    lea     rdx, [rbx + CCTX_HOLDS + rax]
    cmp     dword [rdx + CHOLD_ACTIVE], 0
    je      .got_sl
    inc     ecx
    jmp     .find_sl

.got_sl:
    push    rdx
    sub     rsp, 8                          ; keep 16B alignment
    mov     rdi, rbx
    mov     esi, r13d
    call    _ss_coal_insert_ckpt
    add     rsp, 8
    pop     rdx
    test    eax, eax
    js      .b_full

    mov     dword [rdx + CHOLD_ACTIVE], 1
    mov     eax, [r12 + CTRY_CONN_IDX]
    mov     [rdx + CHOLD_CONN_IDX], eax
    mov     eax, [r12 + CTRY_CONN_GEN]
    mov     [rdx + CHOLD_CONN_GEN], eax
    mov     eax, [r12 + CTRY_REQ_ID]
    mov     [rdx + CHOLD_REQ_ID], eax
    mov     [rdx + CHOLD_TARGET_L], r13d
    mov     rax, [r12 + CTRY_NOW_NS]
    mov     [rdx + CHOLD_START_NS], rax

    lea     rdi, [rdx + CHOLD_PAYLOAD]
    mov     rsi, [r12 + CTRY_PAYLOAD_PTR]
    test    rsi, rsi
    jz      .zpay
    mov     edx, COAL_PAYLOAD_BYTES
    call    _ss_copy_bytes
    jmp     .held_ok
.zpay:
    cld
    xor     eax, eax
    mov     ecx, COAL_PAYLOAD_BYTES / 8
    rep     stosq
.held_ok:
    inc     dword [rbx + CCTX_HOLD_COUNT]
    inc     qword [rbx + CCTX_STAT_HELD]
    mov     eax, COAL_HELD
    jmp     .ret

.b_noact:
    mov     eax, COAL_BYPASS_NO_ACTIVE
    jmp     .b_cnt
.b_mm:
    mov     eax, COAL_BYPASS_MULTIMODAL
    jmp     .b_cnt
.b_short:
    mov     eax, COAL_BYPASS_SHORT
    jmp     .b_cnt
.b_cached:
    mov     eax, COAL_BYPASS_CACHED
    jmp     .b_cnt
.b_passed:
    mov     eax, COAL_BYPASS_PASSED
    jmp     .b_cnt
.b_unheld:
    mov     eax, COAL_BYPASS_UNHELD
    jmp     .b_cnt
.b_full:
    mov     eax, COAL_BYPASS_FULL
    jmp     .b_cnt
.b_salt:
    mov     eax, COAL_BYPASS_SALT
.b_cnt:
    inc     qword [rbx + CCTX_STAT_BYPASSED]
    jmp     .ret
.inv:
    mov     eax, COAL_BYPASS_INVALID
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; u32 coal_next_ckpt(const CoalCtx *ctx [rdi], u32 cur_pos [esi]) -> eax (pos or 0 if none)
coal_next_ckpt:
    xor     eax, eax
    test    rdi, rdi
    jz      .dn
    cmp     dword [rdi + CCTX_ACTIVE], 0
    je      .dn
    mov     ecx, [rdi + CCTX_CKPT_COUNT]
    test    ecx, ecx
    jz      .dn
    lea     r8, [rdi + CCTX_CKPTS]
    xor     edx, edx
.lp:
    cmp     edx, ecx
    jae     .dn
    mov     r9d, [r8 + rdx*4]
    cmp     r9d, esi
    jae     .hit
    inc     edx
    jmp     .lp
.hit:
    mov     eax, r9d
.dn:
    ret

; u32 coal_on_ckpt_saved(CoalCtx *ctx [rdi], u32 saved_pos [esi]) -> eax (count woken)
coal_on_ckpt_saved:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                          ; 4 pushes + ret + 8 = 48B (16B aligned!)
    xor     r14d, r14d                      ; woken count
    test    rdi, rdi
    jz      .ret
    mov     rbx, rdi
    mov     r12d, esi
    inc     qword [rbx + CCTX_STAT_CKPTS_SAVED]

    xor     r13d, r13d
.lp:
    cmp     r13d, COAL_MAX_HOLDS
    jae     .prune
    imul    rax, r13, CHOLD_SIZE
    lea     rcx, [rbx + CCTX_HOLDS + rax]
    cmp     dword [rcx + CHOLD_ACTIVE], 0
    je      .nx
    cmp     [rcx + CHOLD_TARGET_L], r12d
    ja      .nx

    ; Wake held request into ready_q + add to anti-rehold ring
    push    rcx
    sub     rsp, 8
    mov     rdi, rbx
    mov     esi, [rcx + CHOLD_CONN_IDX]
    mov     edx, [rcx + CHOLD_CONN_GEN]
    mov     r8d, COAL_WAKE_CKPT
    lea     r9, [rcx + CHOLD_PAYLOAD]
    mov     ecx, [rcx + CHOLD_REQ_ID]
    call    coal_push_ready
    add     rsp, 8
    pop     rcx

    push    rcx
    sub     rsp, 8
    mov     rdi, rbx
    mov     esi, [rcx + CHOLD_CONN_IDX]
    mov     edx, [rcx + CHOLD_CONN_GEN]
    mov     ecx, [rcx + CHOLD_REQ_ID]
    call    coal_unheld_add
    add     rsp, 8
    pop     rcx

    mov     dword [rcx + CHOLD_ACTIVE], 0
    dec     dword [rbx + CCTX_HOLD_COUNT]
    inc     qword [rbx + CCTX_STAT_WOKEN_CKPT]
    inc     r14d
.nx:
    inc     r13d
    jmp     .lp

.prune:
    mov     rdi, rbx
    call    _ss_coal_prune_ckpts
.ret:
    mov     eax, r14d
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; u32 coal_poll_holds(CoalCtx *ctx [rdi], u64 now_ns [rsi],
;                     int (*is_active_fn)(u32 idx, u32 gen, void *ud) [rdx],
;                     void *user_data [rcx]) -> eax (count dropped + timed out)
coal_poll_holds:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                          ; 6 pushes + ret + 8 = 64B (16B aligned!)
    xor     r15d, r15d                      ; changed count
    test    rdi, rdi
    jz      .ret
    cmp     dword [rdi + CCTX_HOLD_COUNT], 0
    je      .ret
    mov     rbx, rdi
    mov     r12, rsi                        ; now_ns
    mov     r13, rdx                        ; is_active_fn
    mov     r14, rcx                        ; user_data
    xor     ebp, ebp                        ; slot idx

.lp:
    cmp     ebp, COAL_MAX_HOLDS
    jae     .done_scan
    imul    rax, rbp, CHOLD_SIZE
    lea     rcx, [rbx + CCTX_HOLDS + rax]
    cmp     dword [rcx + CHOLD_ACTIVE], 0
    je      .nx

    ; 1. Check client disconnect first (zero wasted push to ready_q!)
    test    r13, r13
    jz      .chk_to
    push    rcx
    sub     rsp, 8
    mov     edi, [rcx + CHOLD_CONN_IDX]
    mov     esi, [rcx + CHOLD_CONN_GEN]
    mov     rdx, r14
    call    r13
    add     rsp, 8
    pop     rcx
    test    eax, eax
    jnz     .chk_to
    mov     dword [rcx + CHOLD_ACTIVE], 0
    dec     dword [rbx + CCTX_HOLD_COUNT]
    inc     qword [rbx + CCTX_STAT_DROPPED_DISC]
    inc     r15d
    jmp     .nx

.chk_to:
    mov     rax, [rcx + CHOLD_START_NS]
    cmp     r12, rax
    jb      .nx                             ; guard non-monotonic clock jump
    mov     rdx, r12
    sub     rdx, rax
    cmp     rdx, [rbx + CCTX_TIMEOUT_NS]
    jb      .nx

    ; Timeout expired -> release into ready_q + add to anti-rehold ring!
    push    rcx
    sub     rsp, 8
    mov     rdi, rbx
    mov     esi, [rcx + CHOLD_CONN_IDX]
    mov     edx, [rcx + CHOLD_CONN_GEN]
    mov     r8d, COAL_WAKE_TIMEOUT
    lea     r9, [rcx + CHOLD_PAYLOAD]
    mov     ecx, [rcx + CHOLD_REQ_ID]
    call    coal_push_ready
    add     rsp, 8
    pop     rcx

    push    rcx
    sub     rsp, 8
    mov     rdi, rbx
    mov     esi, [rcx + CHOLD_CONN_IDX]
    mov     edx, [rcx + CHOLD_CONN_GEN]
    mov     ecx, [rcx + CHOLD_REQ_ID]
    call    coal_unheld_add
    add     rsp, 8
    pop     rcx

    mov     dword [rcx + CHOLD_ACTIVE], 0
    dec     dword [rbx + CCTX_HOLD_COUNT]
    inc     qword [rbx + CCTX_STAT_TIMED_OUT]
    inc     r15d
.nx:
    inc     ebp
    jmp     .lp

.done_scan:
    test    r15d, r15d
    jz      .ret
    mov     rdi, rbx
    call    _ss_coal_prune_ckpts
.ret:
    mov     eax, r15d
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; u32 coal_cancel_conn(CoalCtx *ctx [rdi], u32 conn_idx [esi], u32 conn_gen [edx]) -> eax (removed)
coal_cancel_conn:
    push    rbx
    xor     r8d, r8d
    test    rdi, rdi
    jz      .ret
    mov     rbx, rdi
    xor     ecx, ecx
.lp:
    cmp     ecx, COAL_MAX_HOLDS
    jae     .fin
    imul    rax, rcx, CHOLD_SIZE
    lea     r9, [rbx + CCTX_HOLDS + rax]
    cmp     dword [r9 + CHOLD_ACTIVE], 0
    je      .nx
    cmp     [r9 + CHOLD_CONN_IDX], esi
    jne     .nx
    cmp     [r9 + CHOLD_CONN_GEN], edx
    jne     .nx
    mov     dword [r9 + CHOLD_ACTIVE], 0
    dec     dword [rbx + CCTX_HOLD_COUNT]
    inc     qword [rbx + CCTX_STAT_DROPPED_DISC]
    inc     r8d
.nx:
    inc     ecx
    jmp     .lp
.fin:
    test    r8d, r8d
    jz      .ret
    push    r8
    sub     rsp, 8
    mov     rdi, rbx
    call    _ss_coal_prune_ckpts
    add     rsp, 8
    pop     r8
.ret:
    mov     eax, r8d
    pop     rbx
    ret

; u32 coal_end_prefill(CoalCtx *ctx [rdi]) -> eax (remaining held requests released)
coal_end_prefill:
    push    rbx
    push    r12
    push    r13
    xor     r13d, r13d
    test    rdi, rdi
    jz      .ret
    mov     rbx, rdi
    mov     dword [rbx + CCTX_ACTIVE], 0
    mov     dword [rbx + CCTX_CKPT_COUNT], 0
    cmp     dword [rbx + CCTX_HOLD_COUNT], 0
    je      .ret
    xor     r12d, r12d
.lp:
    cmp     r12d, COAL_MAX_HOLDS
    jae     .ret
    imul    rax, r12, CHOLD_SIZE
    lea     rcx, [rbx + CCTX_HOLDS + rax]
    cmp     dword [rcx + CHOLD_ACTIVE], 0
    je      .nx

    push    rcx
    sub     rsp, 8
    mov     rdi, rbx
    mov     esi, [rcx + CHOLD_CONN_IDX]
    mov     edx, [rcx + CHOLD_CONN_GEN]
    mov     r8d, COAL_WAKE_PREFILL_END
    lea     r9, [rcx + CHOLD_PAYLOAD]
    mov     ecx, [rcx + CHOLD_REQ_ID]
    call    coal_push_ready
    add     rsp, 8
    pop     rcx

    push    rcx
    sub     rsp, 8
    mov     rdi, rbx
    mov     esi, [rcx + CHOLD_CONN_IDX]
    mov     edx, [rcx + CHOLD_CONN_GEN]
    mov     ecx, [rcx + CHOLD_REQ_ID]
    call    coal_unheld_add
    add     rsp, 8
    pop     rcx

    mov     dword [rcx + CHOLD_ACTIVE], 0
    dec     dword [rbx + CCTX_HOLD_COUNT]
    inc     qword [rbx + CCTX_STAT_WOKEN_END]
    inc     r13d
.nx:
    inc     r12d
    jmp     .lp
.ret:
    mov     eax, r13d
    pop     r13
    pop     r12
    pop     rbx
    ret

%endif ; SERVING_SAFETY_INC
