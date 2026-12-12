; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; serve_concurrent.inc - Concurrent Multi-Slot (--serve-slots 2..4) OpenAI
;   HTTP/SSE Event Loop, Proportional-Fair Quantum Scheduler & CopyEngineGate
;
;   Wires Phase-1 multi-slot joint speculative verify (joint_spec_runtime.inc,
;   U in {2, 3, 4} x R in {8, 5, 4}, k_act * R <= 16 on existing BN=16 HMMA)
;   into the live non-blocking epoll OpenAI server (http_openai.inc untouched,
;   0 B diff, < 16 KiB .text preserved!).
;
;   Key properties:
;     - Default --serve-slots 1 never enters this file (100% unchanged path).
;     - Both greedy (temperature == 0, presence_penalty == 0) AND sampled
;       (temperature > 0, top_p, top_k, presence_penalty != 0, seed) text-only
;       requests execute concurrently across up to U GPU slots (with exact
;       untouched greedy fast path when all active slots in a wave are greedy!).
;     - Multimodal image_url requests drain active slots and run on the exact
;       lossless single-slot handler (serve_handle_one_request) with
;       starvation-free alternation.
;     - Proportional-fair quantum scheduler balances chunked prefill against
;       joint speculative decode with hard wait-streak ceilings (no starvation
;       of new arrivals OR active SSE streams).
;     - Starvation-bounded CopyEngineGate (MAX_PEER_STREAK = 4) arbitrates
;       NVLink peer verify steps against host<->device URC offload DMA.
;     - Descending slot allocation (U-1 .. 0) lets initial burst arrivals share
;       fast 512-tok Slot-0 staging + warm DDR4 URC prefix-cache hits; staggered
;       mid-decode arrivals when Slot 0 is occupied prefill in-place via ragged
;       chunked verify (<= 64 tok/quantum) without disturbing Slot 0.
;     - Bounded 16-entry pending & isolated FIFO rings (overflow -> HTTP 503).
;     - Immediate typed HTTP 400 context_over_budget with live active_slots.
;     - Mid-stream TCP RST / EPIPE / ECONNRESET / stop-sequence hit flushes &
;       frees only the disconnected slot with zero disruption to live clients.
;     - Supports %define JSPEC_SRV_PURE_ONLY (standalone pure-CPU x86-64 tests)
;       and %define JSPEC_SRV_MOCK_ENGINE (live loopback TCP E2E mock tests).
;
;   Calling convention: Linux x86-64 System V AMD64 ABI (16-byte aligned).
; ============================================================================
%ifndef SERVE_CONCURRENT_INC
%define SERVE_CONCURRENT_INC

; --- Slot, Queue, Scheduler & Gate Constants ---
%define SRV_MIN_SLOTS               1
%define SRV_MAX_SLOTS               4
%define SRV_MAX_DRAFT_R             8
%define SRV_MAX_BTOT                16
%define SRV_MAX_PENDING             16
%define SRV_MAX_ISOLATED            16
%define SRV_RING_MASK               15
%define SRV_CE_MAX_PEER_STREAK      4
%define SRV_CE_TURN_PEER            0
%define SRV_CE_TURN_OFFLOAD         1

%define SRV_SLOT_FREE               0
%define SRV_SLOT_WAIT_PREFILL       1
%define SRV_SLOT_ACTIVE_DECODE      2
%define SRV_SLOT_FINISHING          3

%define SRV_PMODE_NONE              0
%define SRV_PMODE_STAGE0            1
%define SRV_PMODE_RAGGED            2

%define SRV_ACT_IDLE                0
%define SRV_ACT_DECODE_JSPEC        1
%define SRV_ACT_PREFILL_SLOT        2
%define SRV_ACT_RUN_ISOLATED        3
%define SRV_ACT_OFFLOAD_DMA         4

%define SRV_PREFILL_QUANTUM_STAGE0  512
%define SRV_PREFILL_QUANTUM_RAGGED  64
%define SRV_MAX_PREFILL_WAIT_STEPS  4
%define SRV_MAX_DECODE_WAIT_STEPS   4
%define SRV_IDLE_POLL_MS            50
%define SRV_DF2_WIN                 2048
%define SRV_TOK_BUF_CAP             262144
%define SRV_TC_BUF_CAP              32768
%define SRV_SLOT_SLAB_STRIDE        (SRV_TOK_BUF_CAP * 4 + SRV_TC_BUF_CAP)
%define SRV_FAIR_EPS_US             1000
%define SRV_DEF_MEAN_TAU_Q4         64          ; 4.0 * 16
%define SRV_DEF_PRIO_MILLI          1000        ; 1.0 * 1000

; Measured Dual-V100 QMDv02_02 quantum durations (microseconds)
%define SRV_DUR_DEC_1_US            18500
%define SRV_DUR_DEC_2_US            20550
%define SRV_DUR_DEC_3_US            22830
%define SRV_DUR_DEC_4_US            25770
%define SRV_DUR_PF_512_US           168000
%define SRV_DUR_PF_64_US            47300
%define SRV_DUR_PF_MIN_US           18000

; Standalone HttpParsedReq field fallbacks when JSPEC_SRV_PURE_ONLY is built
; without http_openai.inc.
%ifndef HREQ_SIZE
%define HREQ_CONN_IDX               0
%define HREQ_CONN_GEN               4
%define HREQ_ENDPOINT               8
%define HREQ_FLAGS                  12
%define HREQ_PROMPT_PTR             16
%define HREQ_PROMPT_LEN             24
%define HREQ_MAX_TOKENS             44
%define HREQ_TEMPERATURE            48
%define HREQ_TOP_P                  52
%define HREQ_TOP_K                  56
%define HREQ_SEED                   64
%define HREQ_REQ_ID_NUM             132
%define HREQ_RAW_BODY_PTR           136
%define HREQ_RAW_BODY_LEN           144
%define HREQ_PRESENCE_PENALTY       152
%define HREQ_SIZE                   160
%endif
%ifndef HTTP_REQF_HAS_SEED
%define HTTP_REQF_HAS_SEED          (1 << 3)
%endif
%ifndef SCFG_SIZE
%define SCFG_TEMPERATURE            0
%define SCFG_TOP_P                  4
%define SCFG_TOP_K                  8
%define SCFG_PRESENCE_PENALTY       12
%define SCFG_SEED                   16
%define SCFG_FLAGS                  24
%define SCFG_SIZE                   32
%endif
%ifndef PFX_INVALID_ID
%define PFX_INVALID_ID              0xFFFFFFFF
%endif

; --- SrvCeGate Struct (64 bytes, CopyEngineGate starvation-bounded arbiter) ---
%define CEG_MAX_STREAK              0           ; u32 (default 4)
%define CEG_TURN                    4           ; u32 (0=PEER, 1=OFFLOAD)
%define CEG_PEER_STREAK             8           ; u32 peer entries while offload_waiting > 0
%define CEG_OFFLOAD_WAITING         12          ; u32 pending offload DMA count
%define CEG_OFFLOAD_WAVE_REM        16          ; u32 remaining offload admissions in armed wave
%define CEG_PAD0                    20          ; u32
%define CEG_STAT_PEER_ADM           24          ; u64
%define CEG_STAT_OFFLOAD_ADM        32          ; u64
%define CEG_STAT_OFFLOAD_WAVES      40          ; u64
%define CEG_STAT_PEER_YIELDS        48          ; u64
%define CEG_STAT_MAX_STREAK         56          ; u64
%define CEG_SIZE                    64

; --- SrvSlot Struct (384 bytes per slot, 64B-aligned) ---
%define SSL_STATE                   0           ; u32 (SRV_SLOT_*)
%define SSL_SLOT_ID                 4           ; u32 (0..3)
%define SSL_CONN_IDX                8           ; u32
%define SSL_CONN_GEN                12          ; u32
%define SSL_REQ_ID                  16          ; u32
%define SSL_ENDPOINT                20          ; u32 (HTTP_EP_CHAT/COMPLETIONS)
%define SSL_IS_STREAM               24          ; u32 (0/1)
%define SSL_MAX_GEN                 28          ; u32
%define SSL_N_GEN                   32          ; u32
%define SSL_PROMPT_TOKS             36          ; u32
%define SSL_CACHED_TOKS             40          ; u32
%define SSL_PREFILL_POS             44          ; u32
%define SSL_PREFILL_MODE            48          ; u32 (SRV_PMODE_*)
%define SSL_PREFILL_STARTED         52          ; u32 (0/1)
%define SSL_SEM_CKPT_POS            56          ; u32
%define SSL_PARENT_SLOT             60          ; u32
%define SSL_LAST_CKPT_POS           64          ; u32
%define SSL_FINISH_FLAGS            68          ; u32
%define SSL_ANCHOR_TOK              72          ; u32
%define SSL_DECODE_STEPS            76          ; u32
%define SSL_MEAN_TAU_Q4             80          ; u32 (16..128)
%define SSL_PRIO_MILLI              84          ; u32 (default 1000)
%define SSL_TC_IN_TOOL              88          ; u32 per-slot tool-call XML DFA flag
%define SSL_TC_RAW_LEN              92          ; u32 per-slot tool-call XML byte len
%define SSL_TEMPERATURE             96          ; u32 IEEE-754 f32 bits
%define SSL_DF2_RING_OK             100         ; u32 (1=ring synced, 0=unpopulated)
%define SSL_NEED_PE_SAVE            104         ; u32 (1=save prompt-end URC after tok1)
%define SSL_ABORTED                 108         ; u32 (1=client disconnected / aborted)
%define SSL_CREATED_SEC             112         ; u64
%define SSL_ARRIVAL_SEQ             120         ; u64
%define SSL_ARRIVAL_NS              128         ; u64
%define SSL_TTFT_NS                 136         ; u64
%define SSL_SERVICE_US              144         ; u64
%define SSL_PROMPT_BUF_PTR          152         ; u64 u32[tok_cap]
%define SSL_TC_BUF_PTR              160         ; u64 u8[32768]
%define SSL_CUR_POS                 168         ; u32 logical slot position
%define SSL_SEM_CKPT_NEXT           172         ; u32 deferred last <|im_end|>+1 after penultimate fires
%define SSL_PAD1                    176         ; u64
%define SSL_PAD2                    184         ; u64
%define SSL_REQ_COPY                192         ; u8[160] HttpParsedReq snapshot
%define SSL_SIZE                    384

; --- SrvConcCtx Struct (6912 bytes, 64B-aligned) ---
%define SCX_MAX_SLOTS               0           ; u32 (2..4)
%define SCX_OCCUPIED                4           ; u32 (0..4)
%define SCX_STAGE0_OWNER            8           ; i32 (-1=free, 0..3=slot)
%define SCX_TOK_CAP                 12          ; u32 per-slot prompt token cap
%define SCX_PEND_HEAD               16          ; u32
%define SCX_PEND_TAIL               20          ; u32
%define SCX_PEND_COUNT              24          ; u32 (0..16)
%define SCX_ISO_HEAD                28          ; u32
%define SCX_ISO_TAIL                32          ; u32
%define SCX_ISO_COUNT               36          ; u32 (0..16)
%define SCX_PF_WAIT_STREAK          40          ; u32
%define SCX_DEC_WAIT_STREAK         44          ; u32
%define SCX_ISO_STREAK              48          ; u32
%define SCX_NEED_SUPP_RST           52          ; u32
%define SCX_NEXT_ARR_SEQ            56          ; u64
%define SCX_CE_GATE                 64          ; SrvCeGate (64 B)
%define SCX_SLAB_PTR                128         ; u64
%define SCX_SLAB_BYTES              136         ; u64
%define SCX_STAT_ADMITTED           144         ; u64
%define SCX_STAT_COMPLETED          152         ; u64
%define SCX_STAT_ABORTED            160         ; u64
%define SCX_STAT_REJECT_503         168         ; u64
%define SCX_STAT_REJECT_400         176         ; u64
%define SCX_STAT_ISOLATED           184         ; u64
%define SCX_STAT_JSPEC_STEPS        192         ; u64
%define SCX_STAT_JSPEC_TOKS         200         ; u64
%define SCX_STAT_PF_QUANTA          208         ; u64
%define SCX_STAT_OFFLOAD_TICKS      216         ; u64
%define SCX_STAT_STAGE0_PREFILLS    224         ; u64
%define SCX_STAT_RAGGED_PREFILLS    232         ; u64
%define SCX_STAT_PEAK_ACTIVE        240         ; u64
%define SCX_PAD_HDR                 248         ; u64
%define SCX_SLOTS                   256         ; SrvSlot[4] (1536 B)
%define SCX_PEND_RING               1792        ; HttpParsedReq[16] (2560 B)
%define SCX_ISO_RING                4352        ; HttpParsedReq[16] (2560 B)
%define SCX_SIZE                    6912

global srv_parse_serve_slots_strict, srv_jspec_width_for_active
global srv_req_needs_isolation, srv_req_wants_sampling
global srv_ce_gate_init, srv_ce_gate_should_yield, srv_ce_gate_note_offload_wait
global srv_ce_gate_admit_peer, srv_ce_gate_admit_offload
global srv_pf_weight_scaled
global srv_conc_ctx_init, srv_conc_slot_ptr
global srv_conc_find_free_slot, srv_conc_count_occupied, srv_conc_count_decode
global srv_conc_pend_push, srv_conc_pend_pop
global srv_conc_iso_push, srv_conc_iso_pop
global srv_sched_select_action, srv_conc_format_health_json

section .rodata
align 4
sc_f32_neg2:        dd 0xc0000000
sc_f32_pos2:        dd 0x40000000
align 8
sc_h_j1:            db '{"status":"ok","active_slots":', 0
sc_h_j2:            db ',"max_slots":', 0
sc_h_j3:            db ',"pending":', 0
sc_h_j4:            db ',"isolated":', 0
sc_h_j5:            db '}', 0

section .text

; ============================================================================
; 1. Pure x86-64 CLI Parser, Width Selector & Request Isolation Classifier
; ============================================================================

; i32 srv_parse_serve_slots_strict(const char *s [rdi]) -> eax in {1,2,3,4} or -1
;   Accepts ONLY exact single ASCII digit "1", "2", "3", or "4" followed by NUL.
;   Rejects NULL, "", "0", "5", "-1", "02", "2x", "2 ", " 2", "abc".
srv_parse_serve_slots_strict:
    test    rdi, rdi
    jz      .spss_bad
    movzx   eax, byte [rdi]
    sub     eax, '1'
    cmp     eax, 3
    ja      .spss_bad
    cmp     byte [rdi + 1], 0
    jne     .spss_bad
    inc     eax
    ret
.spss_bad:
    mov     eax, -1
    ret

; u32 srv_jspec_width_for_active(u32 k_active [edi]) -> eax = R (k*R <= 16)
;   1 -> 8, 2 -> 8, 3 -> 5, 4 -> 4, else 0.
srv_jspec_width_for_active:
    cmp     edi, 1
    je      .sjwa_8
    cmp     edi, 2
    je      .sjwa_8
    cmp     edi, 3
    je      .sjwa_5
    cmp     edi, 4
    je      .sjwa_4
    xor     eax, eax
    ret
.sjwa_8:
    mov     eax, 8
    ret
.sjwa_5:
    mov     eax, 5
    ret
.sjwa_4:
    mov     eax, 4
    ret

; i32 srv_req_needs_isolation(const HttpParsedReq *req [rdi], u32 is_multimodal [esi])
;   -> eax = 1 if request MUST drain & execute on lossless single-slot handler,
;            0 if eligible for concurrent multi-slot joint speculative verify.
;   Both greedy (T=0) and sampled (T>0, top_p, top_k, presence_penalty, seed)
;   text-only requests execute concurrently; ONLY multimodal image_url (or NULL)
;   drains to isolated single-slot.
srv_req_needs_isolation:
    test    esi, esi
    jnz     .srni_yes
    test    rdi, rdi
    jz      .srni_yes
    xor     eax, eax
    ret
.srni_yes:
    mov     eax, 1
    ret

; i32 srv_req_wants_sampling(const HttpParsedReq *req [rdi], Pr7SamplerCfg *out_cfg_or_null [rsi],
;                            u64 fallback_seed [rdx]) -> eax = 1 if sampling active else 0
;   Matches serve_runtime.inc sampling activation & OpenAI presence_penalty clamping
;   ([-2.0f, +2.0f], NaN -> 0.0f) identically!
srv_req_wants_sampling:
    test    rdi, rdi
    jz      .srws_zero
    movss   xmm0, [rdi + HREQ_TEMPERATURE]
    movss   xmm1, [rdi + HREQ_TOP_P]
    mov     ecx, [rdi + HREQ_TOP_K]
    movss   xmm2, [rdi + HREQ_PRESENCE_PENALTY]
    ucomiss xmm2, xmm2
    jp      .srws_pp_z
    maxss   xmm2, [rel sc_f32_neg2]
    minss   xmm2, [rel sc_f32_pos2]
    jmp     .srws_pp_ok
.srws_pp_z:
    xorps   xmm2, xmm2
.srws_pp_ok:
    xor     eax, eax
    xorps   xmm3, xmm3
    ucomiss xmm0, xmm3
    ja      .srws_on
    ucomiss xmm2, xmm3
    jp      .srws_chk_out
    je      .srws_chk_out
.srws_on:
    mov     eax, 1
.srws_chk_out:
    test    rsi, rsi
    jz      .srws_ret
    movss   [rsi + SCFG_TEMPERATURE], xmm0
    movss   [rsi + SCFG_TOP_P], xmm1
    mov     [rsi + SCFG_TOP_K], ecx
    movss   [rsi + SCFG_PRESENCE_PENALTY], xmm2
    mov     dword [rsi + SCFG_FLAGS], 0
    mov     dword [rsi + 28], 0
    test    eax, eax
    jz      .srws_seed_z
    test    dword [rdi + HREQ_FLAGS], HTTP_REQF_HAS_SEED
    jz      .srws_seed_fb
    mov     r8, [rdi + HREQ_SEED]
    mov     [rsi + SCFG_SEED], r8
    ret
.srws_seed_fb:
    mov     r8d, [rdi + HREQ_REQ_ID_NUM]
    xor     r8, rdx
    mov     [rsi + SCFG_SEED], r8
    ret
.srws_seed_z:
    mov     qword [rsi + SCFG_SEED], 0
    ret
.srws_zero:
    xor     eax, eax
.srws_ret:
    ret

; ============================================================================
; 2. Starvation-Bounded CopyEngineGate (MAX_PEER_STREAK = 4)
; ============================================================================

; void srv_ce_gate_init(SrvCeGate *g [rdi], u32 max_streak_or_0 [esi])
srv_ce_gate_init:
    test    rdi, rdi
    jz      .scgi_ret
    xor     eax, eax
    mov     [rdi + 0], rax
    mov     [rdi + 8], rax
    mov     [rdi + 16], rax
    mov     [rdi + 24], rax
    mov     [rdi + 32], rax
    mov     [rdi + 40], rax
    mov     [rdi + 48], rax
    mov     [rdi + 56], rax
    test    esi, esi
    jnz     .scgi_set
    mov     esi, SRV_CE_MAX_PEER_STREAK
.scgi_set:
    mov     [rdi + CEG_MAX_STREAK], esi
.scgi_ret:
    ret

; void srv_ce_gate_note_offload_wait(SrvCeGate *g [rdi], u32 delta [esi])
srv_ce_gate_note_offload_wait:
    test    rdi, rdi
    jz      .scgn_ret
    test    esi, esi
    jz      .scgn_ret
    mov     eax, [rdi + CEG_OFFLOAD_WAITING]
    add     eax, esi
    jc      .scgn_sat
    mov     [rdi + CEG_OFFLOAD_WAITING], eax
    ret
.scgn_sat:
    mov     dword [rdi + CEG_OFFLOAD_WAITING], 0xFFFFFFFF
.scgn_ret:
    ret

; i32 srv_ce_gate_should_yield(const SrvCeGate *g [rdi]) -> eax = 1 yield / 0 peer ok
srv_ce_gate_should_yield:
    test    rdi, rdi
    jz      .scgy_no
    cmp     dword [rdi + CEG_OFFLOAD_WAITING], 0
    je      .scgy_no
    cmp     dword [rdi + CEG_TURN], SRV_CE_TURN_OFFLOAD
    je      .scgy_yes
    mov     eax, [rdi + CEG_PEER_STREAK]
    cmp     eax, [rdi + CEG_MAX_STREAK]
    jae     .scgy_yes
.scgy_no:
    xor     eax, eax
    ret
.scgy_yes:
    mov     eax, 1
    ret

; i32 srv_ce_gate_admit_peer(SrvCeGate *g [rdi]) -> eax = 1 admitted / 0 yielded
;   When offload_waiting > 0 and peer_streak >= max_streak, arms an offload wave
;   covering all currently waiting offload ops and yields (returns 0).
srv_ce_gate_admit_peer:
    test    rdi, rdi
    jz      .scgp_no
    mov     ecx, [rdi + CEG_OFFLOAD_WAITING]
    test    ecx, ecx
    jz      .scgp_free
    cmp     dword [rdi + CEG_TURN], SRV_CE_TURN_OFFLOAD
    je      .scgp_yield_only
    mov     eax, [rdi + CEG_PEER_STREAK]
    cmp     eax, [rdi + CEG_MAX_STREAK]
    jb      .scgp_admit_wait
    ; Arm bounded offload wave (mirrors CopyEngineGate._maybe_arm_offload_wave_locked)
    mov     dword [rdi + CEG_TURN], SRV_CE_TURN_OFFLOAD
    mov     [rdi + CEG_OFFLOAD_WAVE_REM], ecx
    mov     dword [rdi + CEG_PEER_STREAK], 0
    inc     qword [rdi + CEG_STAT_OFFLOAD_WAVES]
.scgp_yield_only:
    inc     qword [rdi + CEG_STAT_PEER_YIELDS]
.scgp_no:
    xor     eax, eax
    ret
.scgp_admit_wait:
    inc     eax
    mov     [rdi + CEG_PEER_STREAK], eax
    mov     edx, eax
    cmp     rdx, [rdi + CEG_STAT_MAX_STREAK]
    jbe     .scgp_bump
    mov     [rdi + CEG_STAT_MAX_STREAK], rdx
    jmp     .scgp_bump
.scgp_free:
    mov     dword [rdi + CEG_TURN], SRV_CE_TURN_PEER
    mov     dword [rdi + CEG_PEER_STREAK], 0
    mov     dword [rdi + CEG_OFFLOAD_WAVE_REM], 0
.scgp_bump:
    inc     qword [rdi + CEG_STAT_PEER_ADM]
    mov     eax, 1
    ret

; i32 srv_ce_gate_admit_offload(SrvCeGate *g [rdi]) -> eax = 1 admitted / 0 empty
srv_ce_gate_admit_offload:
    test    rdi, rdi
    jz      .scgo_no
    mov     eax, [rdi + CEG_OFFLOAD_WAITING]
    test    eax, eax
    jz      .scgo_clear
    dec     eax
    mov     [rdi + CEG_OFFLOAD_WAITING], eax
    mov     dword [rdi + CEG_PEER_STREAK], 0
    inc     qword [rdi + CEG_STAT_OFFLOAD_ADM]
    mov     ecx, [rdi + CEG_OFFLOAD_WAVE_REM]
    test    ecx, ecx
    jz      .scgo_chk_rem
    dec     ecx
    mov     [rdi + CEG_OFFLOAD_WAVE_REM], ecx
    test    ecx, ecx
    jz      .scgo_to_peer
.scgo_chk_rem:
    test    eax, eax
    jnz     .scgo_yes
.scgo_to_peer:
    mov     dword [rdi + CEG_TURN], SRV_CE_TURN_PEER
    mov     dword [rdi + CEG_OFFLOAD_WAVE_REM], 0
.scgo_yes:
    mov     eax, 1
    ret
.scgo_clear:
    mov     dword [rdi + CEG_TURN], SRV_CE_TURN_PEER
    mov     dword [rdi + CEG_OFFLOAD_WAVE_REM], 0
.scgo_no:
    xor     eax, eax
    ret

; ============================================================================
; 3. Proportional-Fair Fixed-Point Weight & Quantum Action Selector
; ============================================================================

; u64 srv_pf_weight_scaled(u32 decode_steps [edi], u64 service_us [rsi], u32 prio_milli [edx])
;   Fixed-point equivalent of (prio * (1.0 + 0.15 * min(steps, 10))) / (service_ms + 1.0):
;     age_milli = 1000 + 150 * min(decode_steps, 10)   in [1000..2500]
;     num       = (clamp(prio_milli, 1, 1000000) * age_milli) << 16
;     denom     = service_us + 1000   (saturated on u64 overflow)
;     return max(1, num / denom).
srv_pf_weight_scaled:
    mov     eax, edi
    cmp     eax, 10
    jbe     .spw_cap_ok
    mov     eax, 10
.spw_cap_ok:
    imul    eax, eax, 150
    add     eax, 1000                       ; age_milli in [1000..2500]
    mov     ecx, edx
    test    ecx, ecx
    jnz     .spw_p_lo
    mov     ecx, SRV_DEF_PRIO_MILLI
.spw_p_lo:
    cmp     ecx, 1000000
    jbe     .spw_p_ok
    mov     ecx, 1000000
.spw_p_ok:
    imul    rax, rcx                        ; <= 2.5e9 (fits in 32 bits)
    shl     rax, 16                         ; <= 1.6384e14 (zero u64 overflow!)
    mov     rcx, rsi
    add     rcx, SRV_FAIR_EPS_US
    jnc     .spw_div
    mov     rcx, -1
.spw_div:
    xor     edx, edx
    div     rcx
    test    rax, rax
    jnz     .spw_ret
    mov     eax, 1
.spw_ret:
    ret

; SrvSlot* srv_conc_slot_ptr(SrvConcCtx *ctx [rdi], u32 slot_id [esi]) -> rax
srv_conc_slot_ptr:
    mov     eax, esi
    imul    rax, SSL_SIZE
    lea     rax, [rdi + SCX_SLOTS + rax]
    ret

; void srv_conc_ctx_init(SrvConcCtx *ctx [rdi], u32 max_slots [esi], u32 tok_cap [edx])
srv_conc_ctx_init:
    push    rbx
    push    r12
    push    r13                             ; 3*8 + 8 = 32 (16B aligned)
    test    rdi, rdi
    jz      .scci_ret
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13d, edx
    cld
    xor     eax, eax
    mov     rcx, SCX_SIZE / 8
    rep     stosq
    cmp     r12d, 2
    jae     .scci_lo
    mov     r12d, 2
.scci_lo:
    cmp     r12d, SRV_MAX_SLOTS
    jbe     .scci_hi
    mov     r12d, SRV_MAX_SLOTS
.scci_hi:
    mov     [rbx + SCX_MAX_SLOTS], r12d
    mov     dword [rbx + SCX_STAGE0_OWNER], -1
    test    r13d, r13d
    jnz     .scci_tc
    mov     r13d, SRV_TOK_BUF_CAP
.scci_tc:
    mov     [rbx + SCX_TOK_CAP], r13d
    mov     dword [rbx + SCX_NEED_SUPP_RST], 1
    lea     rdi, [rbx + SCX_CE_GATE]
    mov     esi, SRV_CE_MAX_PEER_STREAK
    call    srv_ce_gate_init
    ; Tag static slot IDs & default priority/tau
    xor     ecx, ecx
.scci_sl:
    cmp     ecx, SRV_MAX_SLOTS
    jae     .scci_ret
    mov     eax, ecx
    imul    rax, SSL_SIZE
    lea     rdx, [rbx + SCX_SLOTS + rax]
    mov     [rdx + SSL_SLOT_ID], ecx
    mov     dword [rdx + SSL_PARENT_SLOT], PFX_INVALID_ID
    mov     dword [rdx + SSL_MEAN_TAU_Q4], SRV_DEF_MEAN_TAU_Q4
    mov     dword [rdx + SSL_PRIO_MILLI], SRV_DEF_PRIO_MILLI
    inc     ecx
    jmp     .scci_sl
.scci_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; i32 srv_conc_find_free_slot(const SrvConcCtx *ctx [rdi]) -> eax = slot_id or -1
;   Allocates in DESCENDING order (U-1 .. 0) so initial multi-client bursts keep
;   Slot 0 free for fast 512-tok STAGE0 prefill + warm DDR4 URC prefix hits!
srv_conc_find_free_slot:
    test    rdi, rdi
    jz      .scff_none
    mov     ecx, [rdi + SCX_MAX_SLOTS]
    test    ecx, ecx
    jz      .scff_none
    cmp     ecx, SRV_MAX_SLOTS
    jbe     .scff_lp0
    mov     ecx, SRV_MAX_SLOTS
.scff_lp0:
    dec     ecx
.scff_lp:
    mov     eax, ecx
    imul    rax, SSL_SIZE
    cmp     dword [rdi + SCX_SLOTS + rax + SSL_STATE], SRV_SLOT_FREE
    je      .scff_hit
    test    ecx, ecx
    jz      .scff_none
    dec     ecx
    jmp     .scff_lp
.scff_hit:
    mov     eax, ecx
    ret
.scff_none:
    mov     eax, -1
    ret

; u32 srv_conc_count_occupied(const SrvConcCtx *ctx [rdi]) -> eax (0..U)
srv_conc_count_occupied:
    xor     eax, eax
    test    rdi, rdi
    jz      .scco_ret
    mov     edx, [rdi + SCX_MAX_SLOTS]
    cmp     edx, SRV_MAX_SLOTS
    jbe     .scco_go
    mov     edx, SRV_MAX_SLOTS
.scco_go:
    xor     ecx, ecx
.scco_lp:
    cmp     ecx, edx
    jae     .scco_ret
    mov     r8d, ecx
    imul    r8, SSL_SIZE
    cmp     dword [rdi + SCX_SLOTS + r8 + SSL_STATE], SRV_SLOT_FREE
    je      .scco_nx
    inc     eax
.scco_nx:
    inc     ecx
    jmp     .scco_lp
.scco_ret:
    ret

; u32 srv_conc_count_decode(const SrvConcCtx *ctx [rdi]) -> eax (0..U)
srv_conc_count_decode:
    xor     eax, eax
    test    rdi, rdi
    jz      .sccd_ret
    mov     edx, [rdi + SCX_MAX_SLOTS]
    cmp     edx, SRV_MAX_SLOTS
    jbe     .sccd_go
    mov     edx, SRV_MAX_SLOTS
.sccd_go:
    xor     ecx, ecx
.sccd_lp:
    cmp     ecx, edx
    jae     .sccd_ret
    mov     r8d, ecx
    imul    r8, SSL_SIZE
    cmp     dword [rdi + SCX_SLOTS + r8 + SSL_STATE], SRV_SLOT_ACTIVE_DECODE
    jne     .sccd_nx
    inc     eax
.sccd_nx:
    inc     ecx
    jmp     .sccd_lp
.sccd_ret:
    ret

; i32 srv_conc_pend_push(SrvConcCtx *ctx [rdi], const HttpParsedReq *req [rsi]) -> eax (0 / -1 full)
srv_conc_pend_push:
    test    rdi, rdi
    jz      .scpp_full
    test    rsi, rsi
    jz      .scpp_full
    mov     eax, [rdi + SCX_PEND_COUNT]
    cmp     eax, SRV_MAX_PENDING
    jae     .scpp_full
    mov     edx, [rdi + SCX_PEND_HEAD]
    mov     r8d, edx
    and     r8d, SRV_RING_MASK
    imul    r8, HREQ_SIZE
    mov     r9, rdi
    lea     rdi, [r9 + SCX_PEND_RING + r8]
    cld
    mov     ecx, HREQ_SIZE / 8
    rep     movsq
    inc     edx
    mov     [r9 + SCX_PEND_HEAD], edx
    inc     dword [r9 + SCX_PEND_COUNT]
    xor     eax, eax
    ret
.scpp_full:
    mov     eax, -1
    ret

; i32 srv_conc_pend_pop(SrvConcCtx *ctx [rdi], HttpParsedReq *out_or_null [rsi]) -> eax (1 / 0 empty)
srv_conc_pend_pop:
    test    rdi, rdi
    jz      .scpo_emp
    cmp     dword [rdi + SCX_PEND_COUNT], 0
    je      .scpo_emp
    mov     edx, [rdi + SCX_PEND_TAIL]
    mov     r8d, edx
    and     r8d, SRV_RING_MASK
    imul    r8, HREQ_SIZE
    mov     r9, rdi
    test    rsi, rsi
    jz      .scpo_adv
    mov     rdi, rsi
    lea     rsi, [r9 + SCX_PEND_RING + r8]
    cld
    mov     ecx, HREQ_SIZE / 8
    rep     movsq
.scpo_adv:
    inc     edx
    mov     [r9 + SCX_PEND_TAIL], edx
    dec     dword [r9 + SCX_PEND_COUNT]
    mov     eax, 1
    ret
.scpo_emp:
    xor     eax, eax
    ret

; i32 srv_conc_iso_push(SrvConcCtx *ctx [rdi], const HttpParsedReq *req [rsi]) -> eax (0 / -1 full)
srv_conc_iso_push:
    test    rdi, rdi
    jz      .scip_full
    test    rsi, rsi
    jz      .scip_full
    mov     eax, [rdi + SCX_ISO_COUNT]
    cmp     eax, SRV_MAX_ISOLATED
    jae     .scip_full
    mov     edx, [rdi + SCX_ISO_HEAD]
    mov     r8d, edx
    and     r8d, SRV_RING_MASK
    imul    r8, HREQ_SIZE
    mov     r9, rdi
    lea     rdi, [r9 + SCX_ISO_RING + r8]
    cld
    mov     ecx, HREQ_SIZE / 8
    rep     movsq
    inc     edx
    mov     [r9 + SCX_ISO_HEAD], edx
    inc     dword [r9 + SCX_ISO_COUNT]
    xor     eax, eax
    ret
.scip_full:
    mov     eax, -1
    ret

; i32 srv_conc_iso_pop(SrvConcCtx *ctx [rdi], HttpParsedReq *out_or_null [rsi]) -> eax (1 / 0 empty)
srv_conc_iso_pop:
    test    rdi, rdi
    jz      .scio_emp
    cmp     dword [rdi + SCX_ISO_COUNT], 0
    je      .scio_emp
    mov     edx, [rdi + SCX_ISO_TAIL]
    mov     r8d, edx
    and     r8d, SRV_RING_MASK
    imul    r8, HREQ_SIZE
    mov     r9, rdi
    test    rsi, rsi
    jz      .scio_adv
    mov     rdi, rsi
    lea     rsi, [r9 + SCX_ISO_RING + r8]
    cld
    mov     ecx, HREQ_SIZE / 8
    rep     movsq
.scio_adv:
    inc     edx
    mov     [r9 + SCX_ISO_TAIL], edx
    dec     dword [r9 + SCX_ISO_COUNT]
    mov     eax, 1
    ret
.scio_emp:
    xor     eax, eax
    ret

; i32 srv_sched_select_action(const SrvConcCtx *ctx [rdi], u32 *out_slot_or_null [rsi])
;   -> eax = SRV_ACT_{IDLE, DECODE_JSPEC, PREFILL_SLOT, RUN_ISOLATED, OFFLOAD_DMA}
;   Pure deterministic selector (does NOT mutate ctx; caller updates streaks after exec).
srv_sched_select_action:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; 6 pushes + ret = 56B; sub rsp, 72 -> 128B (16B aligned!)
    ; [0]=ctx, [8]=out_slot, [16]=k_dec, [20]=p_best, [24]=max_slots, [28]=base_r,
    ; [32]=dec_work, [40]=p_best_w, [48]=p_best_seq, [56]=p_best_score, [64]=occupied
    sub     rsp, 72

    test    rsi, rsi
    jz      .ssa_no_init_out
    mov     dword [rsi], 0
.ssa_no_init_out:
    test    rdi, rdi
    jz      .ssa_idle

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     r12, rdi

    ; 1. CopyEngineGate fairness check: yield after MAX_PEER_STREAK=4 peer ops when offload waits
    lea     rdi, [r12 + SCX_CE_GATE]
    call    srv_ce_gate_should_yield
    test    eax, eax
    jnz     .ssa_offload

    mov     eax, [r12 + SCX_MAX_SLOTS]
    cmp     eax, SRV_MAX_SLOTS
    jbe     .ssa_ms_ok
    mov     eax, SRV_MAX_SLOTS
.ssa_ms_ok:
    mov     [rsp + 24], eax

    ; 2. Scan slots to count ACTIVE_DECODE, occupied, and locate best WAIT_PREFILL slot
    mov     dword [rsp + 16], 0             ; k_dec = 0
    mov     dword [rsp + 20], -1            ; p_best = -1
    mov     qword [rsp + 40], 0             ; p_best_w = 0
    mov     qword [rsp + 48], -1            ; p_best_seq = UINT64_MAX
    mov     dword [rsp + 64], 0             ; occupied = 0

    ; If a slot currently owns Slot-0 staging (STAGE0_OWNER >= 0) and is still WAIT_PREFILL,
    ; lock p_best to it so Slot 0 completes cleanly and never gets overwritten mid-prefill.
    mov     r15d, [r12 + SCX_STAGE0_OWNER]
    cmp     r15d, 0
    jl      .ssa_no_s0
    cmp     r15d, [rsp + 24]
    jae     .ssa_no_s0
    mov     rdi, r12
    mov     esi, r15d
    call    srv_conc_slot_ptr
    cmp     dword [rax + SSL_STATE], SRV_SLOT_WAIT_PREFILL
    jne     .ssa_no_s0
    mov     [rsp + 20], r15d
    mov     edi, [rax + SSL_DECODE_STEPS]
    mov     rsi, [rax + SSL_SERVICE_US]
    mov     edx, [rax + SSL_PRIO_MILLI]
    call    srv_pf_weight_scaled
    mov     [rsp + 40], rax
    jmp     .ssa_scan_start
.ssa_no_s0:
    mov     r15d, -1

.ssa_scan_start:
    xor     ebx, ebx
.ssa_scan_lp:
    cmp     ebx, [rsp + 24]
    jae     .ssa_scan_dn
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rbp, rax
    mov     eax, [rbp + SSL_STATE]
    cmp     eax, SRV_SLOT_FREE
    je      .ssa_scan_nx
    inc     dword [rsp + 64]
    cmp     eax, SRV_SLOT_ACTIVE_DECODE
    jne     .ssa_chk_wp
    inc     dword [rsp + 16]
    jmp     .ssa_scan_nx
.ssa_chk_wp:
    cmp     eax, SRV_SLOT_WAIT_PREFILL
    jne     .ssa_scan_nx
    test    r15d, r15d
    jns     .ssa_scan_nx                    ; locked to in-progress STAGE0 owner
    mov     edi, [rbp + SSL_DECODE_STEPS]
    mov     rsi, [rbp + SSL_SERVICE_US]
    mov     edx, [rbp + SSL_PRIO_MILLI]
    call    srv_pf_weight_scaled
    cmp     dword [rsp + 20], 0
    js      .ssa_take_p
    cmp     rax, [rsp + 40]
    ja      .ssa_take_p
    jb      .ssa_scan_nx
    ; Tie-break by oldest arrival_seq (FIFO)
    mov     rcx, [rbp + SSL_ARRIVAL_SEQ]
    cmp     rcx, [rsp + 48]
    jae     .ssa_scan_nx
.ssa_take_p:
    mov     [rsp + 20], ebx
    mov     [rsp + 40], rax
    mov     rcx, [rbp + SSL_ARRIVAL_SEQ]
    mov     [rsp + 48], rcx
.ssa_scan_nx:
    inc     ebx
    jmp     .ssa_scan_lp

.ssa_scan_dn:
    mov     r13d, [rsp + 16]                ; k_dec
    mov     r14d, [rsp + 20]                ; p_best

    ; 3. Isolated non-greedy/multimodal requests run strictly when all GPU slots are idle
    cmp     dword [rsp + 64], 0
    jne     .ssa_chk_only
    cmp     dword [r12 + SCX_ISO_COUNT], 0
    je      .ssa_idle_chk_off
    ; If greedy requests are waiting AND we already ran an isolated request, let caller admit greedy
    cmp     dword [r12 + SCX_PEND_COUNT], 0
    je      .ssa_iso
    cmp     dword [r12 + SCX_ISO_STREAK], 0
    jne     .ssa_idle_chk_off
.ssa_iso:
    mov     eax, SRV_ACT_RUN_ISOLATED
    jmp     .ssa_ret
.ssa_idle_chk_off:
    ; Drain waiting offload DMA immediately when server is idle (prevents timeout=0 spin!)
    cmp     dword [r12 + SCX_PEND_COUNT], 0
    jne     .ssa_idle
    cmp     dword [r12 + SCX_CE_GATE + CEG_OFFLOAD_WAITING], 0
    jne     .ssa_offload
    jmp     .ssa_idle

.ssa_chk_only:
    test    r13d, r13d
    jnz     .ssa_have_dec
    test    r14d, r14d
    js      .ssa_idle
    jmp     .ssa_pick_pf
.ssa_have_dec:
    test    r14d, r14d
    js      .ssa_pick_dec

    ; 4. Both ACTIVE_DECODE and WAIT_PREFILL exist: enforce bounded starvation guards first
    cmp     dword [r12 + SCX_PF_WAIT_STREAK], SRV_MAX_PREFILL_WAIT_STEPS
    jae     .ssa_pick_pf
    cmp     dword [r12 + SCX_DEC_WAIT_STREAK], SRV_MAX_DECODE_WAIT_STEPS
    jae     .ssa_pick_dec

    ; 5. Proportional-fair score comparison: useful_work * 1000 / quantum_duration_us
    mov     edi, r13d
    call    srv_jspec_width_for_active
    mov     [rsp + 28], eax                 ; base_r
    mov     qword [rsp + 32], 0             ; dec_work = 0
    xor     ebx, ebx
.ssa_dw_lp:
    cmp     ebx, [rsp + 24]
    jae     .ssa_dw_dn
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rbp, rax
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_ACTIVE_DECODE
    jne     .ssa_dw_nx
    mov     edi, [rbp + SSL_DECODE_STEPS]
    mov     rsi, [rbp + SSL_SERVICE_US]
    mov     edx, [rbp + SSL_PRIO_MILLI]
    call    srv_pf_weight_scaled            ; rax = pf_w
    ; exp_emit_q4 = min(base_r * 16, mean_tau_q4, rem_gen * 16)
    mov     ecx, [rsp + 28]
    cmp     dword [rbp + SSL_DF2_RING_OK], 0
    jne     .ssa_dw_r_ok
    mov     ecx, 1
.ssa_dw_r_ok:
    shl     ecx, 4
    mov     edx, [rbp + SSL_MEAN_TAU_Q4]
    test    edx, edx
    jnz     .ssa_dw_t_nz
    mov     edx, 16
.ssa_dw_t_nz:
    cmp     ecx, edx
    jbe     .ssa_dw_rem
    mov     ecx, edx
.ssa_dw_rem:
    mov     edx, [rbp + SSL_MAX_GEN]
    sub     edx, [rbp + SSL_N_GEN]
    jle     .ssa_dw_nx
    cmp     edx, SRV_MAX_DRAFT_R
    jbe     .ssa_dw_rc
    mov     edx, SRV_MAX_DRAFT_R
.ssa_dw_rc:
    shl     edx, 4
    cmp     ecx, edx
    jbe     .ssa_dw_mul
    mov     ecx, edx
.ssa_dw_mul:
    ; beta = 2 -> (2 * exp_emit_q4) / 16 == exp_emit_q4 / 8
    mul     rcx                             ; rdx:rax = pf_w * exp_emit_q4
    shrd    rax, rdx, 3                     ; / 8
    add     [rsp + 32], rax
    jnc     .ssa_dw_nx
    mov     qword [rsp + 32], -1
.ssa_dw_nx:
    inc     ebx
    jmp     .ssa_dw_lp

.ssa_dw_dn:
    ; Select measured Dual-V100 duration for k_dec in {1..4}
    mov     rcx, SRV_DUR_DEC_1_US
    cmp     r13d, 2
    jne     .ssa_d3
    mov     rcx, SRV_DUR_DEC_2_US
    jmp     .ssa_d_div
.ssa_d3:
    cmp     r13d, 3
    jne     .ssa_d4
    mov     rcx, SRV_DUR_DEC_3_US
    jmp     .ssa_d_div
.ssa_d4:
    cmp     r13d, 4
    jne     .ssa_d_div
    mov     rcx, SRV_DUR_DEC_4_US
.ssa_d_div:
    ; dec_score = (dec_work * 1000) / dur_dec_us (use 128-bit rdx:rax div carefully)
    mov     rax, [rsp + 32]
    shr     rax, 4                          ; guard quotient against u64 overflow on huge weights
    mov     r8d, 1000
    mul     r8
    div     rcx
    mov     r15, rax                        ; r15 = dec_score

    ; Compute prefill_score for p_best
    mov     rdi, r12
    mov     esi, r14d
    call    srv_conc_slot_ptr
    mov     rbp, rax
    mov     eax, [rbp + SSL_PROMPT_TOKS]
    sub     eax, [rbp + SSL_PREFILL_POS]
    jle     .ssa_pick_pf                    ; 0 remaining -> finish immediately!
    ; Determine quantum cap based on STAGE0 vs RAGGED
    mov     r8d, SRV_PREFILL_QUANTUM_RAGGED
    mov     r9d, SRV_DUR_PF_64_US
    mov     r10d, SRV_PREFILL_QUANTUM_RAGGED
    cmp     dword [rbp + SSL_PREFILL_STARTED], 0
    je      .ssa_pf_chk_s0
    cmp     dword [rbp + SSL_PREFILL_MODE], SRV_PMODE_STAGE0
    jne     .ssa_pf_cap
    jmp     .ssa_pf_use_s0
.ssa_pf_chk_s0:
    test    r14d, r14d
    jz      .ssa_pf_use_s0
    cmp     dword [r12 + SCX_STAGE0_OWNER], -1
    jne     .ssa_pf_cap
    cmp     dword [r12 + SCX_SLOTS + SSL_STATE], SRV_SLOT_FREE
    jne     .ssa_pf_cap
.ssa_pf_use_s0:
    mov     r8d, SRV_PREFILL_QUANTUM_STAGE0
    mov     r9d, SRV_DUR_PF_512_US
    mov     r10d, SRV_PREFILL_QUANTUM_STAGE0
.ssa_pf_cap:
    cmp     eax, r8d
    jbe     .ssa_pf_dur
    mov     eax, r8d
.ssa_pf_dur:
    mov     ebx, eax                        ; take
    ; dur_pf_us = max(SRV_DUR_PF_MIN_US, (base_dur * take) / base_cap)
    imul    rax, r9
    xor     edx, edx
    div     r10
    cmp     rax, SRV_DUR_PF_MIN_US
    jae     .ssa_pf_sc
    mov     eax, SRV_DUR_PF_MIN_US
.ssa_pf_sc:
    mov     rcx, rax                        ; dur_pf_us
    ; pf_score = ((p_best_w >> 4) * take * 1000) / dur_pf_us
    mov     rax, [rsp + 40]
    shr     rax, 4
    imul    rbx, rbx, 1000
    mul     rbx
    div     rcx
    cmp     rax, r15
    ja      .ssa_pick_pf

.ssa_pick_dec:
    mov     eax, SRV_ACT_DECODE_JSPEC
    jmp     .ssa_ret
.ssa_pick_pf:
    mov     rsi, [rsp + 8]
    test    rsi, rsi
    jz      .ssa_pf_no_out
    mov     [rsi], r14d
.ssa_pf_no_out:
    mov     eax, SRV_ACT_PREFILL_SLOT
    jmp     .ssa_ret
.ssa_offload:
    mov     eax, SRV_ACT_OFFLOAD_DMA
    jmp     .ssa_ret
.ssa_idle:
    xor     eax, eax
.ssa_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 4. Pure Health JSON Formatter Helper (http_openai.inc remains 0 B diff!)
; ============================================================================

; Internal BufWriter helpers for srv_conc_format_health_json (r12=cur, r13=end, r14d=ovf)
_sc_bw_cstr:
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

_sc_bw_u32:
    sub     rsp, 24
    mov     eax, edi
    xor     ecx, ecx
    mov     r8d, 10
.dlp:
    xor     edx, edx
    div     r8d
    add     dl, '0'
    mov     [rsp + rcx], dl
    inc     ecx
    test    eax, eax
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
    add     rsp, 24
    ret
.ovf:
    mov     r14d, 1
    add     rsp, 24
    ret

; i64 srv_conc_format_health_json(char *dst [rdi], u64 cap [rsi], u32 active_slots [edx],
;                                 u32 max_slots [ecx], u32 pending [r8d], u32 isolated [r9d])
;   -> rax = byte length written (> 0) or -1 on invalid arg / overflow.
srv_conc_format_health_json:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                         ; 6*8 + 8 + 24 = 80 (16B aligned)
    test    rdi, rdi
    jz      .sfh_err
    test    rsi, rsi
    jz      .sfh_err
    mov     [rsp + 0], rdi
    mov     [rsp + 8], edx
    mov     [rsp + 12], ecx
    mov     [rsp + 16], r8d
    mov     [rsp + 20], r9d
    mov     r12, rdi
    lea     r13, [rdi + rsi]
    xor     r14d, r14d

    lea     rsi, [rel sc_h_j1]
    call    _sc_bw_cstr
    mov     edi, [rsp + 8]
    call    _sc_bw_u32
    lea     rsi, [rel sc_h_j2]
    call    _sc_bw_cstr
    mov     edi, [rsp + 12]
    call    _sc_bw_u32
    lea     rsi, [rel sc_h_j3]
    call    _sc_bw_cstr
    mov     edi, [rsp + 16]
    call    _sc_bw_u32
    lea     rsi, [rel sc_h_j4]
    call    _sc_bw_cstr
    mov     edi, [rsp + 20]
    call    _sc_bw_u32
    lea     rsi, [rel sc_h_j5]
    call    _sc_bw_cstr

    test    r14d, r14d
    jnz     .sfh_err
    mov     rax, r12
    sub     rax, [rsp + 0]
    jmp     .sfh_ret
.sfh_err:
    mov     rax, -1
.sfh_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 5. Live Concurrent --serve-slots (U = 2..4) Event Loop
;    Compiled whenever JSPEC_SRV_PURE_ONLY is NOT defined (both main.asm and
;    live loopback TCP E2E harnesses with JSPEC_SRV_MOCK_ENGINE).
; ============================================================================
%ifndef JSPEC_SRV_PURE_ONLY

%ifndef JSPEC_SRV_MOCK_ENGINE
extern q38_jspec_bind_df2_slot, q38_jspec_begin_slot, q38_jspec_flush_slot
extern q38_jspec_step, q38_jspec_shutdown
extern q38_jspec_get_slot_pos, q38_jspec_drain_all_taps, q38_jspec_deactivate_slot
extern q38_jspec_zero_slot_ring, q38_jspec_copy_ring_from_slot0
extern q38_jspec_finish_stage0_slot, q38_jspec_init_ragged_slot
extern q38_jspec_prefill_ragged_chunk
extern q38_jspec_config_slot_sampler, q38_jspec_stage0_prep_sampler
extern q38_jspec_stage0_finish_sampler, q38_jspec_note_slot_token
extern df2_supp_reset, df2_supp_note_tokens
%endif

global serve_run_concurrent_loop, srv_conc_run_inited_loop, srv_conc_step_once
global g_srv_conc_ctx

section .rodata
align 8
m_sc_l_slots:   db ", serve_slots=", 0
m_sc_l_width:   db ", R=", 0
m_sc_slab_err:  db "[ERR] serve_concurrent: failed to mmap per-slot prompt/tool buffers", 10, 0
m_sc_req1:      db "[Serve] slot=", 0
m_sc_req2:      db " req=#", 0
m_sc_req3:      db " prompt=", 0
m_sc_req4:      db " cached=", 0
m_sc_req5:      db " gen=", 0
m_sc_req6:      db " ttft=", 0
m_sc_req7:      db " ms steps=", 0
m_sc_req8:      db " active=", 0
m_sc_req9:      db "/", 0
m_sc_nl:        db 10, 0

section .bss
alignb 64
g_srv_conc_ctx:     resb SCX_SIZE
alignb 16
g_sc_tmp_req:       resb HREQ_SIZE
g_sc_acc_toks:      resd (SRV_MAX_SLOTS * SRV_MAX_DRAFT_R)
g_sc_acc_cnts:      resd SRV_MAX_SLOTS
g_sc_slot_ids:      resd SRV_MAX_SLOTS
g_sc_r_per_slot:    resd SRV_MAX_SLOTS
g_sc_tok_tmp:       resb 64

section .text

; Internal: _sc_push_err503(edi = conn_idx, esi = conn_gen)
_sc_push_err503:
    sub     rsp, 8                          ; align stack to 16B before call
    lea     rax, [rel g_http_ev]
    mov     [rax + HTOK_CONN_IDX], edi
    mov     [rax + HTOK_CONN_GEN], esi
    mov     dword [rax + HTOK_TOKEN_ID], 0
    mov     dword [rax + HTOK_FLAGS], HTTP_TOK_ERROR
    mov     dword [rax + HTOK_PROMPT_TOKS], 0
    mov     dword [rax + HTOK_COMPL_TOKS], 0
    mov     dword [rax + HTOK_CACHED_TOKS], 0
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_http_srv]
    mov     rsi, rax
    call    http_server_push_token
    add     rsp, 8
    ret

; Internal: _sc_is_eos(edi = tok_id) -> eax = 1 if EOS else 0
_sc_is_eos:
    mov     ecx, edi                        ; zero-extend to rcx
    lea     rax, [rel g_ctx]
    cmp     rcx, [rax + CTX_EOS_1]
    je      .scie_yes
    cmp     rcx, [rax + CTX_EOS_2]
    je      .scie_yes
    cmp     edi, [rel srv_tok_im_end]
    je      .scie_yes
    xor     eax, eax
    ret
.scie_yes:
    mov     eax, 1
    ret

; Internal: _sc_push_tok_id(rdi = SrvSlot*, esi = tok_id)
_sc_push_tok_id:
    sub     rsp, 8                          ; 16B align before call
    lea     rax, [rel g_http_ev]
    mov     ecx, [rdi + SSL_CONN_IDX]
    mov     [rax + HTOK_CONN_IDX], ecx
    mov     ecx, [rdi + SSL_CONN_GEN]
    mov     [rax + HTOK_CONN_GEN], ecx
    mov     [rax + HTOK_TOKEN_ID], esi
    mov     dword [rax + HTOK_FLAGS], 0
    mov     ecx, [rdi + SSL_PROMPT_TOKS]
    mov     [rax + HTOK_PROMPT_TOKS], ecx
    mov     ecx, [rdi + SSL_N_GEN]
    mov     [rax + HTOK_COMPL_TOKS], ecx
    mov     ecx, [rdi + SSL_CACHED_TOKS]
    mov     [rax + HTOK_CACHED_TOKS], ecx
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_http_srv]
    mov     rsi, rax
    call    http_server_push_token
    add     rsp, 8
    ret

; Internal: _sc_emit_token(rdi = SrvSlot*, esi = tok_id)
;   Per-slot XML/JSON <tool_call> buffering + http_server_push_token (never mixes
;   concurrent slots' tool_call XML payloads!). Caller flushes via poll_once(0).
_sc_emit_token:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                         ; 5*8 + 8 + 16 = 64 (16B aligned)
    mov     r12, rdi                        ; slot*
    mov     ebx, esi                        ; tok_id

    cmp     dword [r12 + SSL_ENDPOINT], HTTP_EP_CHAT
    jne     .scet_direct
    cmp     dword [rel cfg_no_tool_dfa], 0
    jne     .scet_direct
    cmp     qword [r12 + SSL_TC_BUF_PTR], 0
    je      .scet_direct

    cmp     ebx, [rel srv_tok_tool_open]
    jne     .scet_chk_in
    mov     dword [r12 + SSL_TC_IN_TOOL], 1
    mov     dword [r12 + SSL_TC_RAW_LEN], 0
    jmp     .scet_ret

.scet_chk_in:
    cmp     dword [r12 + SSL_TC_IN_TOOL], 0
    je      .scet_direct
    cmp     ebx, [rel srv_tok_tool_close]
    je      .scet_flush_tc

    ; Append decoded token bytes into this slot's private 32 KiB XML buffer
    mov     edi, ebx
    lea     rsi, [rel g_sc_tok_tmp]
    mov     edx, 64
    call    tok_decode_to_buf
    test    eax, eax
    jle     .scet_ret
    mov     ecx, [r12 + SSL_TC_RAW_LEN]
    lea     edx, [ecx + eax]
    cmp     edx, (SRV_TC_BUF_CAP - 8)
    jae     .scet_ret
    cld
    mov     rdi, [r12 + SSL_TC_BUF_PTR]
    add     rdi, rcx
    lea     rsi, [rel g_sc_tok_tmp]
    mov     ecx, eax
    rep     movsb
    add     [r12 + SSL_TC_RAW_LEN], eax
    jmp     .scet_ret

.scet_flush_tc:
    mov     dword [r12 + SSL_TC_IN_TOOL], 0
    mov     ecx, [r12 + SSL_TC_RAW_LEN]
    cmp     ecx, SRV_TC_BUF_CAP
    jbe     .scet_cp_tc
    mov     ecx, SRV_TC_BUF_CAP
.scet_cp_tc:
    mov     [rel srv_tc_raw_len], ecx
    cld
    lea     rdi, [rel srv_tc_raw_buf]
    mov     rsi, [r12 + SSL_TC_BUF_PTR]
    rep     movsb
    call    srv_translate_tool_call         ; rax = payload_ptr, edx = payload_len
    mov     r13, rax                        ; cur ptr
    mov     ebp, edx                        ; rem len

    ; 1. Push tool_open token
    mov     rdi, r12
    mov     esi, [rel srv_tok_tool_open]
    call    _sc_push_tok_id

    ; 2. Push translated JSON payload in <= 32-byte HTOK_TEXT chunks
.scet_ch_lp:
    test    ebp, ebp
    jle     .scet_ch_dn
    mov     r14d, ebp
    cmp     r14d, 32
    jbe     .scet_ch_sz
    mov     r14d, 32
.scet_ch_sz:
    lea     rdi, [rel g_http_ev]
    mov     eax, [r12 + SSL_CONN_IDX]
    mov     [rdi + HTOK_CONN_IDX], eax
    mov     eax, [r12 + SSL_CONN_GEN]
    mov     [rdi + HTOK_CONN_GEN], eax
    mov     dword [rdi + HTOK_TOKEN_ID], 0
    mov     dword [rdi + HTOK_FLAGS], 0
    mov     eax, [r12 + SSL_PROMPT_TOKS]
    mov     [rdi + HTOK_PROMPT_TOKS], eax
    mov     eax, [r12 + SSL_N_GEN]
    mov     [rdi + HTOK_COMPL_TOKS], eax
    mov     eax, [r12 + SSL_CACHED_TOKS]
    mov     [rdi + HTOK_CACHED_TOKS], eax
    mov     [rdi + HTOK_TEXT_LEN], r14d
    cld
    add     rdi, HTOK_TEXT
    mov     rsi, r13
    mov     ecx, r14d
    rep     movsb
    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_ev]
    call    http_server_push_token
    add     r13, r14
    sub     ebp, r14d
    jmp     .scet_ch_lp

.scet_ch_dn:
    ; 3. Push tool_close token
    mov     rdi, r12
    mov     esi, [rel srv_tok_tool_close]
    call    _sc_push_tok_id
    jmp     .scet_ret

.scet_direct:
    mov     rdi, r12
    mov     esi, ebx
    call    _sc_push_tok_id

.scet_ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_release_slot(rdi = SrvConcCtx*, esi = slot_id, edx = is_abort)
;   Deactivates GPU slot state cleanly and resets SrvSlot preserving slab pointers.
_sc_release_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                         ; 5*8 + 8 + 16 = 64 (16B aligned)
    mov     r12, rdi
    mov     ebx, esi
    mov     r14d, edx
    call    srv_conc_slot_ptr
    mov     rbp, rax
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_FREE
    je      .scrs_ret

    mov     edi, ebx
    call    q38_jspec_deactivate_slot

    cmp     [r12 + SCX_STAGE0_OWNER], ebx
    jne     .scrs_no_s0
    mov     dword [r12 + SCX_STAGE0_OWNER], -1
.scrs_no_s0:
    ; Preserve slab pointers across zeroing
    mov     r13, [rbp + SSL_PROMPT_BUF_PTR]
    mov     rax, [rbp + SSL_TC_BUF_PTR]
    mov     [rsp + 0], rax
    cld
    mov     rdi, rbp
    xor     eax, eax
    mov     rcx, SSL_SIZE / 8
    rep     stosq
    mov     [rbp + SSL_SLOT_ID], ebx
    mov     dword [rbp + SSL_PARENT_SLOT], PFX_INVALID_ID
    mov     dword [rbp + SSL_MEAN_TAU_Q4], SRV_DEF_MEAN_TAU_Q4
    mov     dword [rbp + SSL_PRIO_MILLI], SRV_DEF_PRIO_MILLI
    mov     [rbp + SSL_PROMPT_BUF_PTR], r13
    mov     rax, [rsp + 0]
    mov     [rbp + SSL_TC_BUF_PTR], rax

    cmp     dword [r12 + SCX_OCCUPIED], 0
    je      .scrs_occ_ok
    dec     dword [r12 + SCX_OCCUPIED]
.scrs_occ_ok:
    cmp     dword [r12 + SCX_OCCUPIED], 0
    jne     .scrs_cnt
    mov     dword [r12 + SCX_NEED_SUPP_RST], 1
    mov     dword [r12 + SCX_PF_WAIT_STREAK], 0
    mov     dword [r12 + SCX_DEC_WAIT_STREAK], 0
.scrs_cnt:
    test    r14d, r14d
    jz      .scrs_comp
    inc     qword [r12 + SCX_STAT_ABORTED]
    jmp     .scrs_ret
.scrs_comp:
    inc     qword [r12 + SCX_STAT_COMPLETED]
.scrs_ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_finish_slot(rdi = SrvConcCtx*, esi = slot_id)
;   Emits any unclosed <tool_call>, pushes final HTTP_TOK_DONE event with exact usage,
;   logs telemetry, flushes TCP frame, and releases slot.
_sc_finish_slot:
    push    rbx
    push    rbp
    push    r12                             ; 3*8 + 8 = 32 (16B aligned)
    mov     r12, rdi
    mov     ebx, esi
    call    srv_conc_slot_ptr
    mov     rbp, rax
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_FREE
    je      .scfs_ret

    mov     edi, [rbp + SSL_CONN_IDX]
    mov     esi, [rbp + SSL_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jz      .scfs_abort

    cmp     dword [rbp + SSL_TC_IN_TOOL], 0
    je      .scfs_push_done
    mov     rdi, rbp
    mov     esi, [rel srv_tok_tool_close]
    call    _sc_emit_token

.scfs_push_done:
    lea     rax, [rel g_http_ev]
    mov     ecx, [rbp + SSL_CONN_IDX]
    mov     [rax + HTOK_CONN_IDX], ecx
    mov     ecx, [rbp + SSL_CONN_GEN]
    mov     [rax + HTOK_CONN_GEN], ecx
    mov     dword [rax + HTOK_TOKEN_ID], 0
    mov     ecx, [rbp + SSL_FINISH_FLAGS]
    or      ecx, HTTP_TOK_DONE
    mov     [rax + HTOK_FLAGS], ecx
    mov     ecx, [rbp + SSL_PROMPT_TOKS]
    mov     [rax + HTOK_PROMPT_TOKS], ecx
    mov     ecx, [rbp + SSL_N_GEN]
    mov     [rax + HTOK_COMPL_TOKS], ecx
    mov     ecx, [rbp + SSL_CACHED_TOKS]
    mov     [rax + HTOK_CACHED_TOKS], ecx
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_http_srv]
    mov     rsi, rax
    call    http_server_push_token
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once

    ; Compact single-line request telemetry
    lea     rdi, [rel m_sc_req1]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [rel m_sc_req2]
    call    sys_write_str
    mov     edi, [rbp + SSL_REQ_ID]
    call    sys_print_u64
    lea     rdi, [rel m_sc_req3]
    call    sys_write_str
    mov     edi, [rbp + SSL_PROMPT_TOKS]
    call    sys_print_u64
    lea     rdi, [rel m_sc_req4]
    call    sys_write_str
    mov     edi, [rbp + SSL_CACHED_TOKS]
    call    sys_print_u64
    lea     rdi, [rel m_sc_req5]
    call    sys_write_str
    mov     edi, [rbp + SSL_N_GEN]
    call    sys_print_u64
    lea     rdi, [rel m_sc_req6]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rbp + SSL_TTFT_NS]
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_sc_req7]
    call    sys_write_str
    mov     edi, [rbp + SSL_DECODE_STEPS]
    call    sys_print_u64
    lea     rdi, [rel m_sc_req8]
    call    sys_write_str
    mov     edi, [r12 + SCX_OCCUPIED]
    call    sys_print_u64
    lea     rdi, [rel m_sc_req9]
    call    sys_write_str
    mov     edi, [r12 + SCX_MAX_SLOTS]
    call    sys_print_u64
    lea     rdi, [rel m_sc_nl]
    call    sys_write_str

    mov     rdi, r12
    mov     esi, ebx
    xor     edx, edx
    call    _sc_release_slot
    jmp     .scfs_ret

.scfs_abort:
    mov     rdi, r12
    mov     esi, ebx
    mov     edx, 1
    call    _sc_release_slot
.scfs_ret:
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_prune_disconnected(rdi = SrvConcCtx*)
;   Sweeps occupied slots; immediately flushes & frees any slot whose TCP peer
;   disconnected (TCP RST/EPIPE/ECONNRESET) or already hit an HTTP stop sequence.
_sc_prune_disconnected:
    push    rbx
    push    rbp
    push    r12                             ; 3*8 + 8 = 32 (16B aligned)
    mov     r12, rdi
    xor     ebx, ebx
.scpd_lp:
    cmp     ebx, [r12 + SCX_MAX_SLOTS]
    jae     .scpd_ret
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rbp, rax
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_FREE
    je      .scpd_nx
    mov     edi, [rbp + SSL_CONN_IDX]
    mov     esi, [rbp + SSL_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jnz     .scpd_nx
    mov     rdi, r12
    mov     esi, ebx
    mov     edx, 1
    call    _sc_release_slot
.scpd_nx:
    inc     ebx
    jmp     .scpd_lp
.scpd_ret:
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_fail_all_slots_503(rdi = SrvConcCtx*)
_sc_fail_all_slots_503:
    push    rbx
    push    rbp
    push    r12                             ; 3*8 + 8 = 32 (16B aligned)
    mov     r12, rdi
    mov     eax, [rel g_gpu_poisoned]
    or      [rel g_http_srv + HSRV_POISONED], eax
    xor     ebx, ebx
.scfa_lp:
    cmp     ebx, [r12 + SCX_MAX_SLOTS]
    jae     .scfa_fl
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rbp, rax
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_FREE
    je      .scfa_nx
    mov     edi, [rbp + SSL_CONN_IDX]
    mov     esi, [rbp + SSL_CONN_GEN]
    call    _sc_push_err503
    mov     rdi, r12
    mov     esi, ebx
    mov     edx, 1
    call    _sc_release_slot
.scfa_nx:
    inc     ebx
    jmp     .scfa_lp
.scfa_fl:
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_bind_slot_req(rdi = SrvConcCtx*, esi = slot_id, rdx = HttpParsedReq*,
;                             rcx = tok_src_or_null, r8d = n_prompt)
;   Populates free slot slot_id from validated request + encoded tokens.
;   If tok_src_or_null != NULL, copies n_prompt u32 tokens into slot->SSL_PROMPT_BUF_PTR.
_sc_bind_slot_req:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 48                         ; 5*8 + 8 + 48 = 96 (16B aligned; [16..47]=Pr7SamplerCfg)
    mov     r12, rdi                        ; ctx
    mov     ebx, esi                        ; slot_id
    mov     r13, rdx                        ; req*
    mov     r14d, r8d                       ; n_prompt
    mov     [rsp + 0], rcx                  ; tok_src_or_null

    call    srv_conc_slot_ptr
    mov     rbp, rax

    ; Copy token IDs if provided separately (direct-ingest fast path)
    mov     rsi, [rsp + 0]
    test    rsi, rsi
    jz      .scbs_toks_ok
    cld
    mov     rdi, [rbp + SSL_PROMPT_BUF_PTR]
    mov     ecx, r14d
    rep     movsd
.scbs_toks_ok:
    ; Snapshot 160-byte HttpParsedReq
    cld
    lea     rdi, [rbp + SSL_REQ_COPY]
    mov     rsi, r13
    mov     ecx, HREQ_SIZE / 8
    rep     movsq

    mov     dword [rbp + SSL_STATE], SRV_SLOT_WAIT_PREFILL
    mov     [rbp + SSL_SLOT_ID], ebx
    mov     eax, [r13 + HREQ_CONN_IDX]
    mov     [rbp + SSL_CONN_IDX], eax
    mov     eax, [r13 + HREQ_CONN_GEN]
    mov     [rbp + SSL_CONN_GEN], eax
    mov     eax, [r13 + HREQ_REQ_ID_NUM]
    mov     [rbp + SSL_REQ_ID], eax
    mov     eax, [r13 + HREQ_ENDPOINT]
    mov     [rbp + SSL_ENDPOINT], eax
    xor     eax, eax
    test    dword [r13 + HREQ_FLAGS], HTTP_REQF_STREAM
    setnz   al
    mov     [rbp + SSL_IS_STREAM], eax
    mov     eax, [r13 + HREQ_TEMPERATURE]
    mov     [rbp + SSL_TEMPERATURE], eax

    ; Determine max_gen clamped to max(0, g_max_seq - n_prompt)
    mov     eax, [r13 + HREQ_MAX_TOKENS]
    test    dword [r13 + HREQ_FLAGS], HTTP_REQF_HAS_MAX_TOKENS
    jnz     .scbs_mg_has
    mov     eax, 512
.scbs_mg_has:
    mov     ecx, [rel g_max_seq]
    sub     ecx, r14d
    jg      .scbs_mg_cmp
    xor     eax, eax
    jmp     .scbs_mg_st
.scbs_mg_cmp:
    cmp     eax, ecx
    jbe     .scbs_mg_st
    mov     eax, ecx
.scbs_mg_st:
    mov     [rbp + SSL_MAX_GEN], eax
    mov     dword [rbp + SSL_N_GEN], 0
    mov     [rbp + SSL_PROMPT_TOKS], r14d
    mov     dword [rbp + SSL_CACHED_TOKS], 0
    mov     dword [rbp + SSL_PREFILL_POS], 0
    mov     dword [rbp + SSL_CUR_POS], 0
    mov     dword [rbp + SSL_PREFILL_MODE], SRV_PMODE_NONE
    mov     dword [rbp + SSL_PREFILL_STARTED], 0
    mov     dword [rbp + SSL_SEM_CKPT_POS], 0
    mov     dword [rbp + SSL_SEM_CKPT_NEXT], 0
    mov     dword [rbp + SSL_PARENT_SLOT], PFX_INVALID_ID
    mov     dword [rbp + SSL_LAST_CKPT_POS], 0
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_LENGTH
    mov     dword [rbp + SSL_ANCHOR_TOK], 0
    mov     dword [rbp + SSL_DECODE_STEPS], 0
    mov     dword [rbp + SSL_MEAN_TAU_Q4], SRV_DEF_MEAN_TAU_Q4
    mov     dword [rbp + SSL_PRIO_MILLI], SRV_DEF_PRIO_MILLI
    mov     dword [rbp + SSL_TC_IN_TOOL], 0
    mov     dword [rbp + SSL_TC_RAW_LEN], 0
    mov     dword [rbp + SSL_DF2_RING_OK], 1
    mov     dword [rbp + SSL_NEED_PE_SAVE], 0
    mov     dword [rbp + SSL_ABORTED], 0
    mov     qword [rbp + SSL_TTFT_NS], 0
    mov     qword [rbp + SSL_SERVICE_US], 0

    mov     rax, [r12 + SCX_NEXT_ARR_SEQ]
    mov     [rbp + SSL_ARRIVAL_SEQ], rax
    inc     qword [r12 + SCX_NEXT_ARR_SEQ]

    ; Record connection created_sec & arrival monotonic timestamp
    lea     rdi, [rel g_http_srv]
    mov     esi, [rbp + SSL_CONN_IDX]
    call    _http_conn_ptr
    mov     rax, [rax + HC_CREATED_SEC]
    mov     [rbp + SSL_CREATED_SEC], rax
    call    sys_clock_ns
    mov     [rbp + SSL_ARRIVAL_NS], rax

    ; Configure per-slot sampler (T=0 & pp=0 -> greedy fast path; T>0 or pp!=0 -> seeded RNG + clean presence set)
    mov     rdi, r13
    lea     rsi, [rsp + 16]
    mov     rdx, rax
    call    srv_req_wants_sampling
    mov     edi, ebx
    lea     rsi, [rsp + 16]
    mov     edx, eax
    call    q38_jspec_config_slot_sampler

    ; Reset FR-Spec supplemental table when transitioning idle -> active, note tokens
    cmp     dword [r12 + SCX_NEED_SUPP_RST], 0
    je      .scbs_note_toks
    mov     dword [r12 + SCX_NEED_SUPP_RST], 0
    call    df2_supp_reset
.scbs_note_toks:
    mov     rdi, [rbp + SSL_PROMPT_BUF_PTR]
    mov     esi, r14d
    call    df2_supp_note_tokens

    inc     dword [r12 + SCX_OCCUPIED]
    inc     qword [r12 + SCX_STAT_ADMITTED]
    mov     eax, [r12 + SCX_OCCUPIED]
    cmp     rax, [r12 + SCX_STAT_PEAK_ACTIVE]
    jbe     .scbs_ret
    mov     [r12 + SCX_STAT_PEAK_ACTIVE], rax
.scbs_ret:
    add     rsp, 48
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_send_over_budget(rdi = SrvConcCtx*, rsi = HttpParsedReq*, rdx = prompt_toks, rcx = max_ctx)
_sc_send_over_budget:
    push    r12                             ; 1*8 + 8 = 16 (16B aligned)
    mov     r12, rdi
    inc     qword [r12 + SCX_STAT_REJECT_400]
    mov     edi, [rsi + HREQ_CONN_IDX]
    mov     r9d, [rsi + HREQ_ENDPOINT]
    mov     esi, [rsi + HREQ_CONN_GEN]
    mov     r8d, [r12 + SCX_OCCUPIED]       ; accurate live active_slots (0..U)
    call    srv_send_ctx_over_budget_400
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once
    pop     r12
    ret

; Internal: _sc_classify_and_route(rdi = SrvConcCtx*, rsi = HttpParsedReq*)
;   Routes one popped HTTP request: drops closed connections, fails-closed 503 if
;   poisoned, routes T>0/pp!=0/multimodal to iso_ring, validates greedy token length
;   immediately (typed HTTP 400 with live active_slots on overflow!), admits directly
;   if a slot is free and isolated requests are not waiting, else enqueues pend_ring
;   (overflow -> HTTP 503).
_sc_classify_and_route:
    push    rbx
    push    r12
    push    r13                             ; 3*8 + 8 = 32 (16B aligned)
    mov     r12, rdi
    mov     r13, rsi

    mov     edi, [r13 + HREQ_CONN_IDX]
    mov     esi, [r13 + HREQ_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jz      .sccr_ret

    cmp     dword [rel g_gpu_poisoned], 0
    je      .sccr_chk_mm
    or      dword [rel g_http_srv + HSRV_POISONED], 1
    mov     edi, [r13 + HREQ_CONN_IDX]
    mov     esi, [r13 + HREQ_CONN_GEN]
    call    _sc_push_err503
    inc     qword [r12 + SCX_STAT_REJECT_503]
    jmp     .sccr_ret

.sccr_chk_mm:
    mov     rdi, [r13 + HREQ_RAW_BODY_PTR]
    mov     rsi, [r13 + HREQ_RAW_BODY_LEN]
    call    srv_body_has_image_url
    mov     rdi, r13
    mov     esi, eax
    call    srv_req_needs_isolation
    test    eax, eax
    jz      .sccr_greedy

    ; Route non-greedy / presence_penalty / multimodal -> bounded iso_ring
    mov     rdi, r12
    mov     rsi, r13
    call    srv_conc_iso_push
    test    eax, eax
    jns     .sccr_ret
    inc     qword [r12 + SCX_STAT_REJECT_503]
    mov     edi, [r13 + HREQ_CONN_IDX]
    mov     esi, [r13 + HREQ_CONN_GEN]
    call    _sc_push_err503
    jmp     .sccr_ret

.sccr_greedy:
    ; Tokenize immediately into srv_coal_tmp_toks so over-budget requests fail fast (HTTP 400)
    mov     rdi, [r13 + HREQ_PROMPT_PTR]
    lea     rsi, [rel srv_coal_tmp_toks]
    mov     edx, [r12 + SCX_TOK_CAP]
    mov     ecx, 1                          ; raw = 1 (http_openai.inc applied chat template)
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jz      .sccr_503
    js      .sccr_ovf_cap
    mov     ebx, eax                        ; n_prompt
    mov     ecx, [rel g_max_seq]
    cmp     ebx, ecx
    jbe     .sccr_len_ok
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbx
    call    _sc_send_over_budget
    jmp     .sccr_ret

.sccr_ovf_cap:
    mov     edx, [r12 + SCX_TOK_CAP]
    mov     ecx, [rel g_max_seq]
    cmp     ecx, edx
    jbe     .sccr_ovf_send
    mov     ecx, edx
.sccr_ovf_send:
    inc     rdx
    mov     rdi, r12
    mov     rsi, r13
    call    _sc_send_over_budget
    jmp     .sccr_ret

.sccr_len_ok:
    ; Do not starve waiting isolated requests; also preserve FIFO if pend_ring non-empty
    cmp     dword [r12 + SCX_PEND_COUNT], 0
    jne     .sccr_enqueue
    cmp     dword [r12 + SCX_ISO_COUNT], 0
    je      .sccr_try_slot
    cmp     dword [r12 + SCX_ISO_STREAK], 0
    je      .sccr_enqueue
.sccr_try_slot:
    mov     rdi, r12
    call    srv_conc_find_free_slot
    test    eax, eax
    js      .sccr_enqueue
    mov     rdi, r12
    mov     esi, eax
    mov     rdx, r13
    lea     rcx, [rel srv_coal_tmp_toks]
    mov     r8d, ebx
    call    _sc_bind_slot_req
    mov     dword [r12 + SCX_ISO_STREAK], 0
    jmp     .sccr_ret

.sccr_enqueue:
    mov     rdi, r12
    mov     rsi, r13
    call    srv_conc_pend_push
    test    eax, eax
    jns     .sccr_ret
.sccr_503:
    inc     qword [r12 + SCX_STAT_REJECT_503]
    mov     edi, [r13 + HREQ_CONN_IDX]
    mov     esi, [r13 + HREQ_CONN_GEN]
    call    _sc_push_err503
.sccr_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: _sc_ingest_all_ready(rdi = SrvConcCtx*)
;   Drains both g_coal_ctx ready_q (in case isolated single-slot run held arrivals)
;   and g_http_srv SPSC request ring.
_sc_ingest_all_ready:
    push    r12                             ; 1*8 + 8 = 16 (16B aligned)
    mov     r12, rdi
.scia_coal:
    lea     rdi, [rel g_coal_ctx]
    lea     rsi, [rel g_sc_tmp_req]
    xor     edx, edx
    call    coal_pop_ready
    cmp     eax, 1
    jne     .scia_http
    mov     rdi, r12
    lea     rsi, [rel g_sc_tmp_req]
    call    _sc_classify_and_route
    jmp     .scia_coal
.scia_http:
    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_sc_tmp_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .scia_ret
    mov     rdi, r12
    lea     rsi, [rel g_sc_tmp_req]
    call    _sc_classify_and_route
    jmp     .scia_http
.scia_ret:
    pop     r12
    ret

; Internal: _sc_admit_pending(rdi = SrvConcCtx*)
;   Auto-admits queued FIFO greedy requests from pend_ring into freed slots.
;   Pauses new greedy admissions while an isolated request is waiting (unless
;   we just executed an isolated request, preventing isolated-flood starvation!).
_sc_admit_pending:
    push    rbx
    push    rbp
    push    r12                             ; 3*8 + 8 = 32 (16B aligned)
    mov     r12, rdi
    xor     ebp, ebp                        ; admitted_any = 0
.scap_lp:
    cmp     dword [r12 + SCX_PEND_COUNT], 0
    je      .scap_dn
    cmp     dword [r12 + SCX_ISO_COUNT], 0
    je      .scap_slot
    cmp     dword [r12 + SCX_ISO_STREAK], 0
    je      .scap_dn                        ; drain active greedy batch before isolated req
.scap_slot:
    mov     rdi, r12
    call    srv_conc_find_free_slot
    test    eax, eax
    js      .scap_dn
    mov     ebx, eax                        ; free slot_id

    mov     rdi, r12
    lea     rsi, [rel g_sc_tmp_req]
    call    srv_conc_pend_pop
    cmp     eax, 1
    jne     .scap_dn

    mov     edi, [rel g_sc_tmp_req + HREQ_CONN_IDX]
    mov     esi, [rel g_sc_tmp_req + HREQ_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jz      .scap_lp

    ; Encode directly into slot ebx's private prompt token buffer
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rsi, [rax + SSL_PROMPT_BUF_PTR]
    mov     rdi, [rel g_sc_tmp_req + HREQ_PROMPT_PTR]
    mov     edx, [r12 + SCX_TOK_CAP]
    mov     ecx, 1
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jz      .scap_503
    js      .scap_ovf_cap
    mov     ecx, [rel g_max_seq]
    cmp     eax, ecx
    ja      .scap_ovf_ex

    mov     rdi, r12
    mov     esi, ebx
    lea     rdx, [rel g_sc_tmp_req]
    xor     ecx, ecx                        ; tokens already in slot->SSL_PROMPT_BUF_PTR
    mov     r8d, eax
    call    _sc_bind_slot_req
    mov     ebp, 1
    jmp     .scap_lp

.scap_ovf_cap:
    mov     edx, [r12 + SCX_TOK_CAP]
    mov     ecx, [rel g_max_seq]
    cmp     ecx, edx
    jbe     .scap_ovf_s
    mov     ecx, edx
.scap_ovf_s:
    inc     rdx
    jmp     .scap_400
.scap_ovf_ex:
    mov     edx, eax
.scap_400:
    mov     rdi, r12
    lea     rsi, [rel g_sc_tmp_req]
    call    _sc_send_over_budget
    jmp     .scap_lp
.scap_503:
    inc     qword [r12 + SCX_STAT_REJECT_503]
    mov     edi, [rel g_sc_tmp_req + HREQ_CONN_IDX]
    mov     esi, [rel g_sc_tmp_req + HREQ_CONN_GEN]
    call    _sc_push_err503
    jmp     .scap_lp
.scap_dn:
    test    ebp, ebp
    jz      .scap_ret
    mov     dword [r12 + SCX_ISO_STREAK], 0
.scap_ret:
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_exec_prefill(rdi = SrvConcCtx*, esi = slot_id)
;   Advances one proportional-fair prefill quantum for slot_id:
;     - STAGE0 (Slot 0 free): up to 512 tok via fast q38_forward_batch + URC prefix cache.
;     - RAGGED (Slot 0 busy): up to 64 tok (chunks <= 8) in-place without touching Slot 0.
_sc_exec_prefill:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; 6 pushes + ret = 56B; sub rsp, 56 -> 112B (16B aligned!)
    ; [0]=slot_id, [4]=budget_rem, [8]=t0_ns, [16]=n_prompt, [20]=chunk_len, [24]=t_skip
    sub     rsp, 56

    mov     r12, rdi                        ; ctx
    mov     [rsp + 0], esi
    call    srv_conc_slot_ptr
    mov     rbp, rax                        ; slot*
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_WAIT_PREFILL
    jne     .scpf_ret

    ; Belt-and-suspenders guard: slot 0 never starts while another slot owns STAGE0
    mov     eax, [rsp + 0]
    test    eax, eax
    jnz     .scpf_chk_s0_ok
    mov     ecx, [r12 + SCX_STAGE0_OWNER]
    cmp     ecx, -1
    je      .scpf_chk_s0_ok
    test    ecx, ecx
    jnz     .scpf_ret
.scpf_chk_s0_ok:

    call    sys_clock_ns
    mov     [rsp + 8], rax
    mov     r13d, [rbp + SSL_PROMPT_TOKS]
    mov     [rsp + 16], r13d
    mov     r14, [rbp + SSL_PROMPT_BUF_PTR]

    ; Drain active slots' pending shared DF2_TAP_OFF slices before overwriting taps
    call    q38_jspec_drain_all_taps
    test    eax, eax
    js      .scpf_gpu_err

    ; One-time prefill initialization for this slot
    cmp     dword [rbp + SSL_PREFILL_STARTED], 0
    jne     .scpf_run_quantum

    mov     eax, [rsp + 0]
    test    eax, eax
    jz      .scpf_init_s0
    cmp     dword [r12 + SCX_STAGE0_OWNER], -1
    jne     .scpf_init_rag
    cmp     dword [r12 + SCX_SLOTS + SSL_STATE], SRV_SLOT_FREE
    jne     .scpf_init_rag

.scpf_init_s0:
    ; Fence any prior in-flight async URC KV save before resetting/restoring Slot 0!
    call    q38_pfx_async_fence
    mov     eax, [rsp + 0]
    mov     [r12 + SCX_STAGE0_OWNER], eax
    mov     dword [rbp + SSL_PREFILL_MODE], SRV_PMODE_STAGE0
    inc     qword [r12 + SCX_STAT_STAGE0_PREFILLS]

    ; Optional Hybrid DDR4 URC prefix-cache lookup & restore into Slot 0
    cmp     dword [rel g_pfx_active], 0
    je      .scpf_s0_cold
    mov     rdi, r14
    mov     esi, r13d
    xor     edx, edx                        ; text-only ns_salt = 0
    call    q38_pfx_lookup_and_restore
    test    eax, eax
    js      .scpf_gpu_err
    jz      .scpf_s0_cold
    mov     [rbp + SSL_CACHED_TOKS], eax
    mov     [rbp + SSL_PREFILL_POS], eax
    mov     [rbp + SSL_CUR_POS], eax
    mov     ecx, [rel g_pfx_last_slot_id]
    mov     [rbp + SSL_PARENT_SLOT], ecx
    mov     ecx, [rel g_pfx_last_df2_restored]
    mov     [rbp + SSL_DF2_RING_OK], ecx
    ; If slot_id > 0 and ring was restored into Slot 0, copy 20 MiB ring D2D BEFORE suffix ingest!
    mov     edi, [rsp + 0]
    test    edi, edi
    jz      .scpf_s0_plan_sem
    test    ecx, ecx
    jz      .scpf_s0_plan_sem
    call    q38_jspec_copy_ring_from_slot0
    jmp     .scpf_s0_plan_sem

.scpf_s0_cold:
    call    q38_engine_reset
    mov     edi, [rsp + 0]
    test    edi, edi
    jz      .scpf_s0_cold_ok
    call    q38_jspec_zero_slot_ring
.scpf_s0_cold_ok:
    mov     dword [rbp + SSL_CACHED_TOKS], 0
    mov     dword [rbp + SSL_PREFILL_POS], 0
    mov     dword [rbp + SSL_CUR_POS], 0
    mov     dword [rbp + SSL_DF2_RING_OK], 1

.scpf_s0_plan_sem:
    mov     dword [rbp + SSL_SEM_CKPT_POS], 0
    mov     dword [rbp + SSL_SEM_CKPT_NEXT], 0
    cmp     dword [rel g_pfx_active], 0
    je      .scpf_started
    mov     edi, [rel g_pc_evict_only]
    mov     esi, PC_WHY_RELEASE
    mov     edx, r13d
    mov     ecx, [rel g_pc_min_tokens]
    xor     r8d, r8d
    call    pc_evict_policy_should_dump
    test    eax, eax
    jz      .scpf_started
    mov     edx, [rel srv_tok_im_end]
    mov     ecx, r13d
    dec     ecx
.scpf_sem_lp:
    cmp     ecx, [rbp + SSL_CACHED_TOKS]
    jl      .scpf_started
    cmp     [r14 + rcx*4], edx
    je      .scpf_sem_hit
    dec     ecx
    jmp     .scpf_sem_lp
.scpf_sem_hit:
    lea     eax, [ecx + 1]
    cmp     eax, r13d
    jae     .scpf_sem_prev
    mov     [rbp + SSL_SEM_CKPT_POS], eax
.scpf_sem_prev:
    dec     ecx
.scpf_sem_lp2:
    cmp     ecx, [rbp + SSL_CACHED_TOKS]
    jl      .scpf_started
    cmp     [r14 + rcx*4], edx
    je      .scpf_sem_hit2
    dec     ecx
    jmp     .scpf_sem_lp2
.scpf_sem_hit2:
    inc     ecx                             ; prev_sem_ckpt_pos = idx + 1
    cmp     ecx, 64                         ; require >= 64 tokens (at least 1 full KV block)
    jb      .scpf_started
    cmp     ecx, r13d
    jae     .scpf_started
    cmp     ecx, [rbp + SSL_SEM_CKPT_POS]
    je      .scpf_started
    mov     eax, [rbp + SSL_SEM_CKPT_POS]
    mov     [rbp + SSL_SEM_CKPT_POS], ecx   ; fire penultimate first (strictly < last)
    mov     [rbp + SSL_SEM_CKPT_NEXT], eax  ; defer last (COW-chained onto penultimate!)
    jmp     .scpf_started

.scpf_init_rag:
    mov     dword [rbp + SSL_PREFILL_MODE], SRV_PMODE_RAGGED
    inc     qword [r12 + SCX_STAT_RAGGED_PREFILLS]
    mov     edi, [rsp + 0]
    call    q38_jspec_init_ragged_slot
    test    eax, eax
    js      .scpf_gpu_err
    mov     dword [rbp + SSL_CACHED_TOKS], 0
    mov     dword [rbp + SSL_PREFILL_POS], 0
    mov     dword [rbp + SSL_CUR_POS], 0
    mov     dword [rbp + SSL_DF2_RING_OK], 1

.scpf_started:
    mov     dword [rbp + SSL_PREFILL_STARTED], 1

.scpf_run_quantum:
    mov     ebx, [rbp + SSL_PREFILL_POS]    ; pos
    cmp     dword [rbp + SSL_PREFILL_MODE], SRV_PMODE_STAGE0
    jne     .scpf_rag_go

    ; --- STAGE0 Quantum (up to 512 tokens on Slot 0 fast path) ---
    mov     dword [rsp + 4], SRV_PREFILL_QUANTUM_STAGE0
.scpf_s0_lp:
    mov     eax, r13d
    sub     eax, ebx
    jle     .scpf_q_done
    mov     ecx, [rsp + 4]
    test    ecx, ecx
    jle     .scpf_q_done
    cmp     eax, ecx
    jbe     .scpf_s0_sem
    mov     eax, ecx
.scpf_s0_sem:
    mov     ecx, [rbp + SSL_SEM_CKPT_POS]
    cmp     ecx, ebx
    jle     .scpf_s0_q8
    sub     ecx, ebx
    cmp     eax, ecx
    jbe     .scpf_s0_q8
    mov     eax, ecx
.scpf_s0_q8:
    ; Enforce --kv-q8 <=4K / B<=8 chunking invariant (matches serve_runtime.inc!)
    cmp     dword [rel g_kv_q8], 0
    je      .scpf_s0_fwd
    cmp     eax, 8
    jbe     .scpf_s0_fwd
    cmp     ebx, [rel g_kv_fp16_valid_end]
    ja      .scpf_s0_cap8
    cmp     ebx, 4096
    jae     .scpf_s0_cap8
    lea     ecx, [ebx + eax]
    cmp     ecx, 4096
    jbe     .scpf_s0_fwd
    mov     eax, 4096
    sub     eax, ebx
    jmp     .scpf_s0_fwd
.scpf_s0_cap8:
    mov     eax, 8
.scpf_s0_fwd:
    mov     [rsp + 20], eax                 ; ck
    xor     ecx, ecx
    lea     edx, [ebx + eax]
    cmp     edx, r13d
    setl    cl
    mov     [rsp + 28], ecx                 ; is_intermediate (1 = skip tail, 0 = final chunk)
%ifdef HAVE_PF_SKIP_TAIL
    mov     [rel g_pf_skip_tail], ecx
%endif
    test    ecx, ecx
    jz      .scpf_s0_final_sm
    mov     dword [rel g_sampling_active], 0
    jmp     .scpf_s0_call
.scpf_s0_final_sm:
    mov     edi, [rsp + 0]
    call    q38_jspec_stage0_prep_sampler
.scpf_s0_call:
    lea     rdi, [r14 + rbx*4]
    mov     esi, [rsp + 20]
    mov     edx, ebx
    call    q38_forward_batch
    mov     r15d, eax
    cmp     dword [rsp + 28], 0
    jne     .scpf_s0_chk_err
    mov     edi, [rsp + 0]
    call    q38_jspec_stage0_finish_sampler
.scpf_s0_chk_err:
    test    r15d, r15d
    js      .scpf_gpu_err
    mov     [rbp + SSL_ANCHOR_TOK], r15d

    ; Ingest final <= W=2048 prompt tokens into slot's private 5L DFlash2 KV ring
    cmp     dword [rbp + SSL_DF2_RING_OK], 0
    je      .scpf_s0_adv
    mov     r15d, [rsp + 20]                ; ck
    mov     ecx, r13d
    sub     ecx, SRV_DF2_WIN
    jns     .scpf_wlo_ok
    xor     ecx, ecx
.scpf_wlo_ok:
    lea     edx, [ebx + r15d]
    cmp     edx, ecx
    jle     .scpf_s0_adv
    sub     ecx, ebx                        ; t_skip = win_lo - pos
    jns     .scpf_ts_ok
    xor     ecx, ecx
.scpf_ts_ok:
    mov     [rsp + 24], ecx                 ; t_skip
    mov     edi, [rsp + 0]
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    mov     edi, [rsp + 24]                 ; row_off = t_skip
    mov     esi, r15d
    sub     esi, edi                        ; count = ck - t_skip
    lea     edx, [ebx + edi]                ; global_pos0 = pos + t_skip
    call    q38_df2_ingest_tap_slice
    mov     r15, rax
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    test    r15, r15
    js      .scpf_gpu_err

.scpf_s0_adv:
    mov     eax, [rsp + 20]
    add     ebx, eax
    sub     [rsp + 4], eax
    mov     [rbp + SSL_PREFILL_POS], ebx
    mov     [rbp + SSL_CUR_POS], ebx

    ; Optional semantic <|im_end|> URC snapshot (penultimate then last, COW-chained!)
    cmp     ebx, [rbp + SSL_SEM_CKPT_POS]
    jne     .scpf_s0_lp
    mov     dword [rbp + SSL_LAST_CKPT_POS], ebx
    mov     eax, [rbp + SSL_SEM_CKPT_NEXT]
    mov     [rbp + SSL_SEM_CKPT_POS], eax
    mov     dword [rbp + SSL_SEM_CKPT_NEXT], 0
    ; Only mark df2_ring_synced=1 when staging slot 0 AND the DF2 ring window covers ebx
    xor     eax, eax
    cmp     dword [rsp + 0], 0
    jne     .scpf_sem_rs
    cmp     r13d, SRV_DF2_WIN
    jbe     .scpf_sem_df2_ok
    lea     edx, [ebx + 64]
    cmp     edx, r13d
    jb      .scpf_sem_rs
.scpf_sem_df2_ok:
    mov     eax, [rbp + SSL_DF2_RING_OK]
.scpf_sem_rs:
    mov     [rel g_df2_ring_synced], eax
    mov     rdi, r14
    mov     esi, ebx
    xor     edx, edx
    mov     ecx, [rbp + SSL_PARENT_SLOT]
    mov     r8d, PFX_SLF_SEMANTIC
    call    q38_pfx_save_checkpoint
    test    eax, eax
    js      .scpf_s0_lp
    mov     [rbp + SSL_PARENT_SLOT], eax
    jmp     .scpf_s0_lp

    ; --- RAGGED In-Place Quantum (up to 64 tokens, chunks <= 8, Slot 0 untouched!) ---
.scpf_rag_go:
    mov     dword [rsp + 4], SRV_PREFILL_QUANTUM_RAGGED
.scpf_rag_lp:
    mov     eax, r13d
    sub     eax, ebx
    jle     .scpf_q_done
    mov     ecx, [rsp + 4]
    test    ecx, ecx
    jle     .scpf_q_done
    cmp     eax, ecx
    jbe     .scpf_rag_c8
    mov     eax, ecx
.scpf_rag_c8:
    cmp     eax, SRV_MAX_DRAFT_R
    jbe     .scpf_rag_ing
    mov     eax, SRV_MAX_DRAFT_R
.scpf_rag_ing:
    mov     [rsp + 20], eax
    xor     ecx, ecx                        ; ingest_ring = 0
    mov     edx, r13d
    sub     edx, SRV_DF2_WIN
    jns     .scpf_rw_ok
    xor     edx, edx
.scpf_rw_ok:
    lea     r8d, [ebx + eax]
    cmp     r8d, edx
    jle     .scpf_rag_call
    mov     ecx, 1
.scpf_rag_call:
    xor     r8d, r8d
    lea     edx, [ebx + eax]
    cmp     edx, r13d
    setge   r8b                             ; is_final_chunk (1 on final prompt chunk -> sample Tok 1)
    mov     edi, [rsp + 0]
    lea     rsi, [r14 + rbx*4]
    mov     edx, eax
    call    q38_jspec_prefill_ragged_chunk
    test    eax, eax
    js      .scpf_gpu_err
    mov     [rbp + SSL_ANCHOR_TOK], eax
    mov     eax, [rsp + 20]
    add     ebx, eax
    sub     [rsp + 4], eax
    mov     [rbp + SSL_PREFILL_POS], ebx
    mov     [rbp + SSL_CUR_POS], ebx
    jmp     .scpf_rag_lp

.scpf_q_done:
    ; Update service accounting & fairness streaks
    call    sys_clock_ns
    mov     r15, rax                        ; now_ns
    sub     rax, [rsp + 8]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    test    rax, rax
    jnz     .scpf_us_nz
    mov     eax, 1
.scpf_us_nz:
    add     [rbp + SSL_SERVICE_US], rax
    inc     qword [r12 + SCX_STAT_PF_QUANTA]
    mov     dword [r12 + SCX_PF_WAIT_STREAK], 0
    mov     rdi, r12
    call    srv_conc_count_decode
    test    eax, eax
    jz      .scpf_chk_fin
    inc     dword [r12 + SCX_DEC_WAIT_STREAK]

.scpf_chk_fin:
    cmp     ebx, r13d
    jl      .scpf_ret

    ; --- Prefill Completed! Record TTFT, emit Token 1, async URC save, arm decode ---
    mov     rax, r15
    sub     rax, [rbp + SSL_ARRIVAL_NS]
    mov     [rbp + SSL_TTFT_NS], rax

    ; Plan prompt-end URC snapshot (STAGE0 only, policy-gated)
    mov     dword [rbp + SSL_NEED_PE_SAVE], 0
    cmp     dword [rbp + SSL_PREFILL_MODE], SRV_PMODE_STAGE0
    jne     .scpf_tok1
    cmp     dword [rel g_pfx_active], 0
    je      .scpf_tok1
    mov     edi, [rel g_pc_evict_only]
    mov     esi, PC_WHY_RELEASE
    mov     edx, r13d
    mov     ecx, [rel g_pc_min_tokens]
    xor     r8d, r8d
    call    pc_evict_policy_should_dump
    test    eax, eax
    jz      .scpf_tok1
    mov     ecx, [rbp + SSL_LAST_CKPT_POS]
    test    ecx, ecx
    jz      .scpf_pe_yes
    mov     eax, r13d
    sub     eax, ecx
    cmp     eax, 16
    jbe     .scpf_tok1
.scpf_pe_yes:
    mov     dword [rbp + SSL_NEED_PE_SAVE], 1

.scpf_tok1:
    ; Check max_gen == 0 or EOS on Token 1 BEFORE emitting over SSE
    mov     r15d, 0                         ; finish_now = 0
    cmp     dword [rbp + SSL_MAX_GEN], 0
    jne     .scpf_chk_eos1
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_LENGTH
    mov     r15d, 1
    jmp     .scpf_post_t1
.scpf_chk_eos1:
    mov     edi, [rbp + SSL_ANCHOR_TOK]
    call    _sc_is_eos
    test    eax, eax
    jz      .scpf_emit_t1
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_STOP
    mov     r15d, 1
    jmp     .scpf_post_t1
.scpf_emit_t1:
    mov     dword [rbp + SSL_N_GEN], 1
    mov     edi, [rsp + 0]
    mov     esi, [rbp + SSL_ANCHOR_TOK]
    call    q38_jspec_note_slot_token
    mov     rdi, rbp
    mov     esi, [rbp + SSL_ANCHOR_TOK]
    call    _sc_emit_token
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once
    mov     eax, [rbp + SSL_N_GEN]
    cmp     eax, [rbp + SSL_MAX_GEN]
    jb      .scpf_chk_mseq1
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_LENGTH
    mov     r15d, 1
    jmp     .scpf_post_t1
.scpf_chk_mseq1:
    cmp     r13d, [rel g_max_seq]
    jb      .scpf_post_t1
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_LENGTH
    mov     r15d, 1

.scpf_post_t1:
    ; Optional async prompt-end URC save BEFORE finish_stage0 normalizes g_conv_parity!
    cmp     dword [rbp + SSL_NEED_PE_SAVE], 0
    je      .scpf_pub_s0
    mov     dword [rbp + SSL_NEED_PE_SAVE], 0
    xor     eax, eax
    cmp     dword [rsp + 0], 0
    jne     .scpf_pe_rs
    mov     eax, [rbp + SSL_DF2_RING_OK]
.scpf_pe_rs:
    mov     [rel g_df2_ring_synced], eax
    mov     rdi, r14
    mov     esi, r13d
    xor     edx, edx
    mov     ecx, [rbp + SSL_PARENT_SLOT]
    mov     r8d, PFX_SLF_PROMPT_END
    call    q38_pfx_save_checkpoint_async
    lea     rdi, [r12 + SCX_CE_GATE]
    mov     esi, 1
    call    srv_ce_gate_note_offload_wait

.scpf_pub_s0:
    cmp     dword [rbp + SSL_PREFILL_MODE], SRV_PMODE_STAGE0
    jne     .scpf_arm_dec
    mov     edi, [rsp + 0]
    mov     esi, r13d
    mov     edx, [rbp + SSL_ANCHOR_TOK]
    call    q38_jspec_finish_stage0_slot
    mov     dword [r12 + SCX_STAGE0_OWNER], -1
    test    eax, eax
    js      .scpf_gpu_err

.scpf_arm_dec:
    test    r15d, r15d
    jz      .scpf_go_act
    mov     rdi, r12
    mov     esi, [rsp + 0]
    call    _sc_finish_slot
    jmp     .scpf_ret
.scpf_go_act:
    mov     edi, [rbp + SSL_CONN_IDX]
    mov     esi, [rbp + SSL_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jnz     .scpf_set_act
    mov     rdi, r12
    mov     esi, [rsp + 0]
    mov     edx, 1
    call    _sc_release_slot
    jmp     .scpf_ret
.scpf_set_act:
    mov     dword [rbp + SSL_STATE], SRV_SLOT_ACTIVE_DECODE
    jmp     .scpf_ret

.scpf_gpu_err:
    mov     rdi, r12
    call    _sc_fail_all_slots_503
.scpf_ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_exec_decode(rdi = SrvConcCtx*)
;   Runs one joint speculative verify step (q38_jspec_step) across all ACTIVE_DECODE
;   slots (R = 8 for 1..2, 5 for 3, 4 for 4 -> k_act * R <= 16), emits newly committed
;   tokens immediately, flushes SSE over TCP, finishes completed slots, prunes RSTs.
_sc_exec_decode:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; 6 pushes + ret = 56B; sub rsp, 40 -> 96B (16B aligned!)
    ; [0]=k_act, [4]=base_r, [8]=t0_ns, [16]=per_slot_us, [24]=j_idx, [28]=a_s
    sub     rsp, 40
    mov     r12, rdi

    ; Gather eligible ACTIVE_DECODE slots (finishing any already at limit)
    xor     r13d, r13d                      ; k_act = 0
    xor     ebx, ebx
.sced_g_lp:
    cmp     ebx, [r12 + SCX_MAX_SLOTS]
    jae     .sced_g_dn
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rbp, rax
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_ACTIVE_DECODE
    jne     .sced_g_nx
    mov     eax, [rbp + SSL_MAX_GEN]
    sub     eax, [rbp + SSL_N_GEN]
    jle     .sced_g_fin
    mov     ecx, [rel g_max_seq]
    sub     ecx, [rbp + SSL_CUR_POS]
    jle     .sced_g_fin
    lea     rdx, [rel g_sc_slot_ids]
    mov     [rdx + r13*4], ebx
    inc     r13d
    jmp     .sced_g_nx
.sced_g_fin:
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_LENGTH
    mov     rdi, r12
    mov     esi, ebx
    call    _sc_finish_slot
.sced_g_nx:
    inc     ebx
    jmp     .sced_g_lp

.sced_g_dn:
    test    r13d, r13d
    jz      .sced_ret
    mov     [rsp + 0], r13d

    ; Arbitrate peer NVLink compute step through CopyEngineGate (MAX_PEER_STREAK = 4)
    lea     rdi, [r12 + SCX_CE_GATE]
    call    srv_ce_gate_admit_peer
    test    eax, eax
    jnz     .sced_widths
    ; Gate armed an offload wave: poll/fence once and return so loop services wave
    call    q38_async_kv_poll_hook
    jmp     .sced_ret

.sced_widths:
    mov     edi, r13d
    call    srv_jspec_width_for_active
    mov     [rsp + 4], eax                  ; base_r
    xor     ebx, ebx
.sced_w_lp:
    cmp     ebx, r13d
    jae     .sced_step
    lea     rdx, [rel g_sc_slot_ids]
    mov     esi, [rdx + rbx*4]
    mov     rdi, r12
    call    srv_conc_slot_ptr
    mov     rbp, rax
    mov     eax, [rsp + 4]
    cmp     dword [rbp + SSL_DF2_RING_OK], 0
    jne     .sced_w_rem
    mov     eax, 1                          ; ring-less warm hit: plain verify in BN=16 pass
.sced_w_rem:
    mov     ecx, [rbp + SSL_MAX_GEN]
    sub     ecx, [rbp + SSL_N_GEN]
    cmp     eax, ecx
    jbe     .sced_w_seq
    mov     eax, ecx
.sced_w_seq:
    mov     ecx, [rel g_max_seq]
    sub     ecx, [rbp + SSL_CUR_POS]
    cmp     eax, ecx
    jbe     .sced_w_st
    mov     eax, ecx
.sced_w_st:
    lea     rdx, [rel g_sc_r_per_slot]
    mov     [rdx + rbx*4], eax
    inc     ebx
    jmp     .sced_w_lp

.sced_step:
    call    q38_async_kv_poll_hook
    call    sys_clock_ns
    mov     [rsp + 8], rax

    lea     rdi, [rel g_sc_slot_ids]
    lea     rsi, [rel g_sc_r_per_slot]
    mov     edx, r13d
    lea     rcx, [rel g_sc_acc_toks]
    lea     r8,  [rel g_sc_acc_cnts]
    call    q38_jspec_step
    test    eax, eax
    js      .sced_gpu_err

    inc     qword [r12 + SCX_STAT_JSPEC_STEPS]
    mov     ecx, eax
    add     [r12 + SCX_STAT_JSPEC_TOKS], rcx

    call    sys_clock_ns
    sub     rax, [rsp + 8]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx                             ; step_us
    xor     edx, edx
    mov     ecx, r13d
    div     rcx                             ; per_slot_us
    test    rax, rax
    jnz     .sced_us_nz
    mov     eax, 1
.sced_us_nz:
    mov     [rsp + 16], rax

    ; Update fairness streaks
    mov     dword [r12 + SCX_DEC_WAIT_STREAK], 0
    xor     ecx, ecx
    xor     ebx, ebx
.sced_wp_chk:
    cmp     ebx, [r12 + SCX_MAX_SLOTS]
    jae     .sced_wp_dn
    mov     eax, ebx
    imul    rax, SSL_SIZE
    cmp     dword [r12 + SCX_SLOTS + rax + SSL_STATE], SRV_SLOT_WAIT_PREFILL
    jne     .sced_wp_nx
    mov     ecx, 1
.sced_wp_nx:
    inc     ebx
    jmp     .sced_wp_chk
.sced_wp_dn:
    test    ecx, ecx
    jz      .sced_emit_all
    inc     dword [r12 + SCX_PF_WAIT_STREAK]

    ; Emit newly accepted tokens [0..a_s-1] immediately for every active slot
.sced_emit_all:
    xor     ebx, ebx
.sced_sl_lp:
    cmp     ebx, [rsp + 0]
    jae     .sced_flush_tcp
    lea     rdx, [rel g_sc_slot_ids]
    mov     r14d, [rdx + rbx*4]             ; slot_id
    mov     rdi, r12
    mov     esi, r14d
    call    srv_conc_slot_ptr
    mov     rbp, rax
    lea     rdx, [rel g_sc_acc_cnts]
    mov     r15d, [rdx + rbx*4]             ; a_s
    mov     [rsp + 28], r15d

    ; Account service_us, decode_steps, logical cur_pos & mean_tau EMA (alpha=0.25)
    mov     rax, [rsp + 16]
    add     [rbp + SSL_SERVICE_US], rax
    inc     dword [rbp + SSL_DECODE_STEPS]
    add     [rbp + SSL_CUR_POS], r15d
    mov     eax, [rbp + SSL_MEAN_TAU_Q4]
    imul    eax, eax, 3
    mov     ecx, r15d
    shl     ecx, 4
    add     eax, ecx
    shr     eax, 2
    cmp     eax, 16
    jae     .sced_tau_ok
    mov     eax, 16
.sced_tau_ok:
    mov     [rbp + SSL_MEAN_TAU_Q4], eax

    mov     dword [rsp + 24], 0             ; j = 0
.sced_tk_lp:
    mov     ecx, [rsp + 24]
    cmp     ecx, [rsp + 28]
    jge     .sced_sl_nx
    mov     eax, ebx
    shl     eax, 3                          ; i * 8
    add     eax, ecx                        ; i * 8 + j
    lea     rdx, [rel g_sc_acc_toks]
    mov     r15d, [rdx + rax*4]             ; t_new
    mov     edi, r15d
    call    _sc_is_eos
    test    eax, eax
    jnz     .sced_hit_eos

    inc     dword [rbp + SSL_N_GEN]
    mov     rdi, rbp
    mov     esi, r15d
    call    _sc_emit_token

    mov     eax, [rbp + SSL_N_GEN]
    cmp     eax, [rbp + SSL_MAX_GEN]
    jae     .sced_hit_len
    inc     dword [rsp + 24]
    jmp     .sced_tk_lp

.sced_hit_eos:
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_STOP
    mov     dword [rbp + SSL_STATE], SRV_SLOT_FINISHING
    jmp     .sced_sl_nx
.sced_hit_len:
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_LENGTH
    mov     dword [rbp + SSL_STATE], SRV_SLOT_FINISHING
.sced_sl_nx:
    cmp     dword [rbp + SSL_STATE], SRV_SLOT_ACTIVE_DECODE
    jne     .sced_sl_inc
    mov     eax, [rbp + SSL_CUR_POS]
    cmp     eax, [rel g_max_seq]
    jb      .sced_sl_inc
    mov     dword [rbp + SSL_FINISH_FLAGS], HTTP_TOK_FINISH_LENGTH
    mov     dword [rbp + SSL_STATE], SRV_SLOT_FINISHING
.sced_sl_inc:
    inc     ebx
    jmp     .sced_sl_lp

.sced_flush_tcp:
    ; Push all SSE frames onto live client sockets in a single non-blocking poll
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once

    ; Finish completed slots and prune any mid-stream TCP RST / stop-hit slots
    xor     ebx, ebx
.sced_fin_lp:
    cmp     ebx, [r12 + SCX_MAX_SLOTS]
    jae     .sced_ret
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rbp, rax
    mov     eax, [rbp + SSL_STATE]
    cmp     eax, SRV_SLOT_FINISHING
    je      .sced_do_fin
    cmp     eax, SRV_SLOT_FREE
    je      .sced_fin_nx
    mov     edi, [rbp + SSL_CONN_IDX]
    mov     esi, [rbp + SSL_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jnz     .sced_fin_nx
    mov     rdi, r12
    mov     esi, ebx
    mov     edx, 1
    call    _sc_release_slot
    jmp     .sced_fin_nx
.sced_do_fin:
    mov     rdi, r12
    mov     esi, ebx
    call    _sc_finish_slot
.sced_fin_nx:
    inc     ebx
    jmp     .sced_fin_lp

.sced_gpu_err:
    mov     rdi, r12
    call    _sc_fail_all_slots_503
.sced_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_exec_isolated(rdi = SrvConcCtx*)
;   Runs one drained multimodal image_url request via the exact lossless existing
;   single-slot handler (serve_handle_one_request).
_sc_exec_isolated:
    push    r12                             ; 1*8 + 8 = 16 (16B aligned)
    mov     r12, rdi
.scei_pop:
    mov     rdi, r12
    lea     rsi, [rel g_http_req]
    call    srv_conc_iso_pop
    cmp     eax, 1
    jne     .scei_ret
    mov     edi, [rel g_http_req + HREQ_CONN_IDX]
    mov     esi, [rel g_http_req + HREQ_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jz      .scei_pop
    ; Ensure DFlash2 graphs are bound to Slot 0 & single-slot evict-only tracker reset
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    mov     dword [rel srv_live_valid], 0
    call    serve_handle_one_request
    mov     dword [rel srv_live_valid], 0
    mov     dword [r12 + SCX_NEED_SUPP_RST], 1
    inc     qword [r12 + SCX_STAT_ISOLATED]
    inc     dword [r12 + SCX_ISO_STREAK]
    ; Immediately drain any requests woken/held in g_coal_ctx during single-slot prefill!
    mov     rdi, r12
    call    _sc_ingest_all_ready
.scei_ret:
    pop     r12
    ret

; Internal: _sc_exec_offload(rdi = SrvConcCtx*)
;   Services one waiting host<->device URC offload DMA admission granted by CopyEngineGate.
;   If peer_streak reached max_streak while turn==PEER, arms the full offload wave first
;   so all currently waiting offload ops complete before returning turn to PEER.
_sc_exec_offload:
    push    r12                             ; 1*8 + 8 = 16 (16B aligned)
    mov     r12, rdi
    cmp     dword [r12 + SCX_CE_GATE + CEG_TURN], SRV_CE_TURN_PEER
    jne     .sceo_adm
    mov     eax, [r12 + SCX_CE_GATE + CEG_PEER_STREAK]
    cmp     eax, [r12 + SCX_CE_GATE + CEG_MAX_STREAK]
    jb      .sceo_adm
    lea     rdi, [r12 + SCX_CE_GATE]
    call    srv_ce_gate_admit_peer          ; returns 0 & arms full wave + wave/yield stats
.sceo_adm:
    lea     rdi, [r12 + SCX_CE_GATE]
    call    srv_ce_gate_admit_offload
    test    eax, eax
    jz      .sceo_ret
    inc     qword [r12 + SCX_STAT_OFFLOAD_TICKS]
    call    q38_async_kv_poll_hook
    cmp     dword [r12 + SCX_CE_GATE + CEG_OFFLOAD_WAITING], 0
    jne     .sceo_ret
    call    q38_pfx_async_fence
.sceo_ret:
    pop     r12
    ret

; Public: i32 srv_conc_step_once(SrvConcCtx *ctx [rdi]) -> eax = SRV_ACT_* executed (or -1 err)
;   Executes one complete non-blocking poll -> prune -> ingest -> admit -> schedule -> dispatch tick.
srv_conc_step_once:
    push    rbx
    push    r12
    sub     rsp, 24                         ; 2*8 + 8 + 24 = 48 (16B aligned)
    mov     r12, rdi

    mov     eax, [rel g_gpu_poisoned]
    or      [rel g_http_srv + HSRV_POISONED], eax

    ; timeout = 0 ms whenever any slot / pending / isolated / offload work exists; 50 ms when idle
    mov     esi, SRV_IDLE_POLL_MS
    mov     eax, [r12 + SCX_OCCUPIED]
    or      eax, [r12 + SCX_PEND_COUNT]
    or      eax, [r12 + SCX_ISO_COUNT]
    or      eax, [r12 + SCX_CE_GATE + CEG_OFFLOAD_WAITING]
    jz      .scso_poll
    xor     esi, esi
.scso_poll:
    lea     rdi, [rel g_http_srv]
    call    http_server_poll_once
    test    rax, rax
    js      .scso_err

    ; 1. Drop dead/disconnected sockets before scheduling GPU work
    mov     rdi, r12
    call    _sc_prune_disconnected

    ; 2. Ingest newly completed HTTP requests (plus any coal ready_q items)
    mov     rdi, r12
    call    _sc_ingest_all_ready

    ; 3. Auto-admit queued pending FIFO greedy requests into freed slots
    mov     rdi, r12
    call    _sc_admit_pending

    ; 4. Select next proportional-fair quantum / gate action
    mov     dword [rsp + 0], 0
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    call    srv_sched_select_action
    mov     ebx, eax

    cmp     ebx, SRV_ACT_OFFLOAD_DMA
    je      .scso_offload
    cmp     ebx, SRV_ACT_RUN_ISOLATED
    je      .scso_iso
    cmp     ebx, SRV_ACT_PREFILL_SLOT
    je      .scso_pf
    cmp     ebx, SRV_ACT_DECODE_JSPEC
    je      .scso_dec
    jmp     .scso_done

.scso_offload:
    mov     rdi, r12
    call    _sc_exec_offload
    jmp     .scso_done
.scso_iso:
    mov     rdi, r12
    call    _sc_exec_isolated
    jmp     .scso_done
.scso_pf:
    mov     rdi, r12
    mov     esi, [rsp + 0]
    call    _sc_exec_prefill
    jmp     .scso_done
.scso_dec:
    mov     rdi, r12
    call    _sc_exec_decode
.scso_done:
    mov     eax, ebx
    jmp     .scso_ret
.scso_err:
    mov     eax, -1
.scso_ret:
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

; Internal: _sc_alloc_slabs(rdi = SrvConcCtx*) -> eax = 0 OK / -1 err
;   Dynamically mmaps U * (tok_cap * 4 + 32768) bytes (page-aligned) so --serve-slots 1
;   incurs 0 B static BSS bloat.
_sc_alloc_slabs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8                          ; 4*8 + 8 + 8 = 48 (16B aligned)
    mov     r12, rdi
    mov     eax, [r12 + SCX_TOK_CAP]
    shl     rax, 2
    add     rax, SRV_TC_BUF_CAP
    add     rax, 4095
    and     rax, ~4095
    mov     r13, rax                        ; per_slot_stride
    mov     ecx, [r12 + SCX_MAX_SLOTS]
    imul    rax, rcx                        ; total_bytes
    mov     rbp, rax
    mov     rdi, rax
    call    sys_mmap_anon
    cmp     rax, -4095
    jae     .scas_err
    mov     [r12 + SCX_SLAB_PTR], rax
    mov     [r12 + SCX_SLAB_BYTES], rbp

    mov     edx, [r12 + SCX_TOK_CAP]
    shl     rdx, 2                          ; tc_off = tok_cap * 4
    xor     ebx, ebx
.scas_lp:
    cmp     ebx, [r12 + SCX_MAX_SLOTS]
    jae     .scas_ok
    mov     rdi, r12
    mov     esi, ebx
    call    srv_conc_slot_ptr
    mov     rcx, rbx
    imul    rcx, r13
    add     rcx, [r12 + SCX_SLAB_PTR]
    mov     [rax + SSL_PROMPT_BUF_PTR], rcx
    lea     r8, [rcx + rdx]
    mov     [rax + SSL_TC_BUF_PTR], r8
    inc     ebx
    jmp     .scas_lp
.scas_ok:
    xor     eax, eax
    jmp     .scas_ret
.scas_err:
    mov     eax, -1
.scas_ret:
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: _sc_free_slabs(rdi = SrvConcCtx*)
_sc_free_slabs:
    push    rbx
    push    r12
    sub     rsp, 8                          ; 2*8 + 8 + 8 = 32 (16B aligned)
    mov     r12, rdi
    ; Deactivate any remaining occupied slots cleanly before freeing buffers
    xor     ebx, ebx
.scfs2_lp:
    cmp     ebx, [r12 + SCX_MAX_SLOTS]
    jae     .scfs2_um
    mov     rdi, r12
    mov     esi, ebx
    mov     edx, 1
    call    _sc_release_slot
    inc     ebx
    jmp     .scfs2_lp
.scfs2_um:
    mov     rdi, [r12 + SCX_SLAB_PTR]
    test    rdi, rdi
    jz      .scfs2_ret
    mov     rsi, [r12 + SCX_SLAB_BYTES]
    mov     qword [r12 + SCX_SLAB_PTR], 0
    mov     qword [r12 + SCX_SLAB_BYTES], 0
    call    sys_munmap
.scfs2_ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Public: i64 srv_conc_run_inited_loop(u32 max_slots [edi], u32 tok_cap [esi]) -> rax = 0 / -1
;   Runs the live concurrent event loop assuming g_http_srv is already initialized
;   via http_server_init (shared by serve_run_concurrent_loop and loopback TCP tests!).
srv_conc_run_inited_loop:
    push    rbx
    push    r12
    sub     rsp, 8                          ; 2*8 + 8 + 8 = 32 (16B aligned)
    mov     ebx, edi
    mov     r12d, esi

    mov     dword [rel srv_live_valid], 0
    mov     dword [rel srv_coal_active], 0
    lea     rdi, [rel g_coal_ctx]
    mov     esi, COAL_MIN_SHARED
    mov     rdx, COAL_TIMEOUT_NS
    call    coal_init

    lea     rdi, [rel g_srv_conc_ctx]
    mov     esi, ebx
    mov     edx, r12d
    call    srv_conc_ctx_init

    lea     rdi, [rel g_srv_conc_ctx]
    call    _sc_alloc_slabs
    test    eax, eax
    js      .scr_slab_fail

.scr_lp:
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .scr_done
    cmp     dword [rel g_http_srv + HSRV_STOP_FLAG], 0
    jne     .scr_done
    lea     rdi, [rel g_srv_conc_ctx]
    call    srv_conc_step_once
    test    eax, eax
    js      .scr_done
    jmp     .scr_lp

.scr_done:
    lea     rdi, [rel g_coal_ctx]
    call    coal_end_prefill
    lea     rdi, [rel g_srv_conc_ctx]
    call    _sc_free_slabs
    mov     dword [rel srv_live_valid], 0
    xor     eax, eax
    jmp     .scr_ret

.scr_slab_fail:
    lea     rdi, [rel m_sc_slab_err]
    call    sys_write_str
    mov     rax, -1
.scr_ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Public: i64 serve_run_concurrent_loop() -> rax = 0 clean shutdown / -1 err
;   Top-level entry for --serve --serve-slots <2..4> (called from main.asm).
serve_run_concurrent_loop:
    push    rbx
    push    r12
    sub     rsp, 8                          ; 2*8 + 8 + 8 = 32 (16B aligned)

    mov     rdi, [rel cfg_serve_addr]
    call    srv_parse_host_port

    cld
    lea     rdi, [rel g_http_cfg]
    xor     eax, eax
    mov     ecx, HCFG_SIZE / 8
    rep     stosq

    lea     rbx, [rel g_http_cfg]
    mov     eax, [rel srv_bind_ip_be]
    mov     [rbx + HCFG_BIND_IPV4_BE], eax
    mov     eax, [rel srv_bind_port]
    mov     [rbx + HCFG_PORT], ax
    mov     word [rbx + HCFG_MAX_CONNS], HTTP_MAX_CONNS
    mov     eax, [rel cfg_max_body_mb]
    test    eax, eax
    jnz     .srcl_mb_ok
    mov     eax, 16
.srcl_mb_ok:
    shl     rax, 20
    mov     [rbx + HCFG_MAX_BODY_BYTES], rax
    mov     dword [rbx + HCFG_HDR_TIMEOUT_MS], HTTP_DEFAULT_HDR_TO_MS
    mov     dword [rbx + HCFG_BODY_TIMEOUT_MS], HTTP_DEFAULT_BODY_TO_MS

    mov     rdi, [rel cfg_model_id]
    test    rdi, rdi
    jnz     .srcl_mid
    lea     rdi, [rel http_def_model]
.srcl_mid:
    mov     [rbx + HCFG_MODEL_ID_PTR], rdi
    call    str_len
    mov     [rbx + HCFG_MODEL_ID_LEN], eax

    mov     rdi, [rel cfg_api_key]
    test    rdi, rdi
    jz      .srcl_nokey
    mov     [rbx + HCFG_API_KEY_PTR], rdi
    call    str_len
    mov     [rbx + HCFG_API_KEY_LEN], eax
.srcl_nokey:

    mov     eax, HTTP_CFG_INSTALL_SIGNALS
    cmp     dword [rel srv_bind_ip_be], 0
    jne     .srcl_f1
    or      eax, HTTP_CFG_BIND_ANY
.srcl_f1:
    cmp     dword [rel cfg_prefill_think], 0
    je      .srcl_f2
    or      eax, HTTP_CFG_PREFILL_THINK
.srcl_f2:
    cmp     dword [rel cfg_no_think_dfa], 0
    je      .srcl_f3
    or      eax, HTTP_CFG_DISABLE_THINK_DFA
.srcl_f3:
    cmp     dword [rel cfg_no_tool_dfa], 0
    je      .srcl_f4
    or      eax, HTTP_CFG_DISABLE_TOOL_DFA
.srcl_f4:
    mov     [rbx + HCFG_FLAGS], eax

    mov     qword [rbx + HCFG_ON_REQUEST], 0
    lea     rax, [rel tok_decode_to_buf]
    mov     [rbx + HCFG_ON_DETOKENIZE], rax

    mov     eax, [rel gg_tok_think_open]
    test    eax, eax
    jg      .srcl_to
    mov     eax, HTTP_TOK_THINK_OPEN_DEF
.srcl_to:
    mov     [rbx + HCFG_TOK_THINK_OPEN], eax

    mov     eax, [rel gg_tok_think_close]
    test    eax, eax
    jg      .srcl_tc
    mov     eax, HTTP_TOK_THINK_CLOSE_DEF
.srcl_tc:
    mov     [rbx + HCFG_TOK_THINK_CLOSE], eax

    mov     eax, [rel gg_tok_tool_open]
    test    eax, eax
    jg      .srcl_tlo
    mov     eax, HTTP_TOK_TOOL_OPEN_DEF
.srcl_tlo:
    mov     [rbx + HCFG_TOK_TOOL_OPEN], eax
    mov     [rel srv_tok_tool_open], eax

    mov     eax, [rel gg_tok_tool_close]
    test    eax, eax
    jg      .srcl_tlc
    mov     eax, HTTP_TOK_TOOL_CLOSE_DEF
.srcl_tlc:
    mov     [rbx + HCFG_TOK_TOOL_CLOSE], eax
    mov     [rel srv_tok_tool_close], eax

    mov     eax, [rel gg_im_end]
    test    eax, eax
    jg      .srcl_ime
    mov     eax, 248046
.srcl_ime:
    mov     [rel srv_tok_im_end], eax

    lea     rdi, [rel g_http_srv]
    mov     rsi, rbx
    call    http_server_init
    test    eax, eax
    js      .srcl_init_fail

%ifdef HAVE_NVL_ABORT_PTRS
    ; Register host-mapped GPU NVLink watchdog abort words with SIGINT/SIGTERM handler
    mov     rax, [rel g_nvl_abort_ptrs]
    mov     [rel http_sig_abort_ptrs], rax
    mov     rax, [rel g_nvl_abort_ptrs + 8]
    mov     [rel http_sig_abort_ptrs + 8], rax
%endif

    ; Startup banner including live serve_slots & nominal R
    lea     rdi, [rel m_srv_listen1]
    call    sys_write_str
    mov     edi, [rel srv_bind_ip_be]
    call    srv_print_ipv4
    lea     rdi, [rel m_srv_colon]
    call    sys_write_str
    movzx   edi, word [rel g_http_srv + HSRV_BOUND_PORT]
    call    sys_print_u64
    lea     rdi, [rel m_srv_listen2]
    call    sys_write_str
    mov     rdi, [rel g_http_cfg + HCFG_MODEL_ID_PTR]
    call    sys_write_str
    lea     rdi, [rel m_srv_listen3]
    call    sys_write_str
    mov     edi, [rel g_pfx_budget_mib]
    call    sys_print_u64
    lea     rdi, [rel m_srv_listen4]
    call    sys_write_str
    mov     edi, [rel g_vis_inited]
    call    sys_print_u64
    lea     rdi, [rel m_srv_listen5]
    call    sys_write_str
    mov     edi, 1
    call    sys_print_u64
    lea     rdi, [rel m_sc_l_slots]
    call    sys_write_str
    mov     edi, [rel cfg_serve_slots]
    call    sys_print_u64
    lea     rdi, [rel m_sc_l_width]
    call    sys_write_str
    mov     edi, [rel cfg_serve_slots]
    call    srv_jspec_width_for_active
    mov     edi, eax
    call    sys_print_u64
    lea     rdi, [rel m_srv_listen6]
    call    sys_write_str

    cmp     dword [rel g_pc_evict_only], 0
    je      .srcl_run
    cmp     dword [rel g_pfx_active], 0
    je      .srcl_run
    lea     rdi, [rel m_srv_pceo1]
    call    sys_write_str
    mov     edi, [rel g_pc_min_tokens]
    call    sys_print_u64
    lea     rdi, [rel m_srv_pceo2]
    call    sys_write_str

.srcl_run:
    mov     edi, [rel cfg_serve_slots]
    mov     esi, SRV_TOK_BUF_CAP
    call    srv_conc_run_inited_loop
    mov     r12, rax

    lea     rdi, [rel m_srv_bye]
    call    sys_write_str
    mov     qword [rel http_sig_abort_ptrs], 0
    mov     qword [rel http_sig_abort_ptrs + 8], 0
    lea     rdi, [rel g_http_srv]
    call    http_server_destroy
    call    q38_pr4_shutdown
    mov     rax, r12
    test    rax, rax
    js      .srcl_ret
    xor     eax, eax
    cmp     dword [rel g_gpu_poisoned], 0
    je      .srcl_ret
    mov     rax, -1
    jmp     .srcl_ret

.srcl_init_fail:
    lea     rdi, [rel m_srv_init_err]
    call    sys_write_str
    mov     rax, -1
.srcl_ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

%endif ; !JSPEC_SRV_PURE_ONLY
%endif ; SERVE_CONCURRENT_INC
