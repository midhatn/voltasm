; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; http_openai.inc - PR #4 (P0 SOTA) Pure x86-64 NASM Zero-Libc OpenAI
;   HTTP/1.1 + SSE Embedded Server (`--serve [host:]port`)
;
;   Zero libc. Zero Python. Zero external dependencies. < 16 KiB .text.
;   Direct Linux x86-64 syscalls: socket, setsockopt (SO_REUSEADDR/TCP_NODELAY),
;   bind, listen, getsockname, accept4 (SOCK_NONBLOCK|SOCK_CLOEXEC),
;   epoll_create1, epoll_ctl, epoll_wait, read, write, sendto (MSG_NOSIGNAL),
;   close, eventfd2, clock_gettime, mmap, munmap, rt_sigaction, rt_sigreturn.
;
; Features (Full OpenWebUI / Cursor / Cline / Hermes / OpenAI SDK Support):
;   1. Routes: GET /health, GET /v1/models, OPTIONS * (CORS preflight),
;      POST /v1/chat/completions, POST /v1/completions (stream: true SSE
;      chunked `data: {...}\n\n` + `data: [DONE]\n\n` & stream: false JSON).
;   2. Full OpenAI JSON Schema: messages[].content as String OR Content-Part
;      Array ([{"type":"text","text":"..."}]), role:"developer" -> system,
;      role:"tool" -> <tool_response>, verbatim tools[] -> <tools>,
;      max_tokens & max_completion_tokens, temperature, top_p, top_k, stop,
;      seed, stream_options.include_usage (prompt_tokens, completion_tokens,
;      prompt_tokens_details.cached_tokens), optional constant-time Bearer /
;      X-Api-Key auth, and up to 16 MiB request bodies (256K-token prompts!).
;   3. Bjoern Hoehrmann 364-byte UTF-8 DFA (validates inbound JSON strings AND
;      buffers incomplete trailing multi-byte UTF-8 sequences across SSE tokens
;      so emojis/CJK are NEVER split!) + exact RFC 8259 JSON unescaper/escaper.
;   4. Token-ID Qwen3.8 Streaming DFA: <think>(248068)/</think>(248069) ->
;      delta.reasoning_content vs delta.content (including prefilled <think>\n
;      mode!), <tool_call>(248058)/</tool_call>(248059) -> delta.tool_calls
;      (all overridable dynamically from GGUF vocab!), plus strict
;      HDFA_CONTENT-only stop-sequence enforcement.
;   5. Hardening: RFC 9112 CL+TE smuggling rejection (400), obs-fold rejection,
;      Slowloris header/body deadlines (408), oversized body rejection (413),
;      HTTP/1.1 keep-alive + pipelining, EPIPE/ECONNRESET without SIGPIPE,
;      clean SIGINT/SIGTERM eventfd wakeup & shutdown.
;   6. Dual Engine ABI: Lock-free SPSC ReqRing[64] + TokRing[4096] + eventfd
;      OR direct in-process `on_request` callback.
;
; Calling Convention: Linux x86-64 System V AMD64 ABI (16B stack-aligned).
; ============================================================================
%ifndef HTTP_OPENAI_INC
%define HTTP_OPENAI_INC

; --- Return / Error Codes ---
%define HTTP_OK                     0
%define HTTP_ERR_INVALID           -1
%define HTTP_ERR_FULL              -2
%define HTTP_ERR_SYSCALL           -3
%define HTTP_ERR_MMAP              -4

; --- Server Limits & Buffer Sizes ---
%define HTTP_MAX_CONNS              64
%define HTTP_HDR_BUF_SZ             16384       ; 16 KiB header cap
%define HTTP_RX_FAST_SZ             65536       ; 64 KiB inline body slab
%define HTTP_PROMPT_FAST_SZ         65536       ; 64 KiB inline prompt slab
%define HTTP_TX_FAST_SZ             65536       ; 64 KiB inline tx slab
%define HTTP_TOOL_BUF_SZ            16384       ; 16 KiB tool_call JSON buffer
%define HTTP_ACCUM_CONTENT_SZ       65536       ; 64 KiB non-streaming content
%define HTTP_ACCUM_REASON_SZ        32768       ; 32 KiB non-streaming reasoning
%define HTTP_ACCUM_TOOLS_SZ         32768       ; 32 KiB tool_calls staging (full 16 KiB escaped)
%define HTTP_DEFAULT_MAX_BODY       16777216    ; 16 MiB (fits 256K-token prompts!)
%define HTTP_DEFAULT_HDR_TO_MS      10000       ; 10 s Slowloris header deadline
%define HTTP_DEFAULT_BODY_TO_MS     30000       ; 30 s Slowloris body deadline
%define HTTP_REQ_RING_CAP           64
%define HTTP_REQ_RING_MASK          63
%define HTTP_TOK_RING_CAP           4096
%define HTTP_TOK_RING_MASK          4095
%define HTTP_JSON_MAX_DEPTH         64

; --- Default Qwen3.8-27B 248K Special Token IDs (override via HCFG_TOK_* / GGUF vocab) ---
%define HTTP_TOK_THINK_OPEN_DEF     248068
%define HTTP_TOK_THINK_CLOSE_DEF    248069
%define HTTP_TOK_TOOL_OPEN_DEF      248058
%define HTTP_TOK_TOOL_CLOSE_DEF     248059

; --- Config Flags (HttpServerConfig.flags) ---
%define HTTP_CFG_BIND_ANY           (1 << 0)
%define HTTP_CFG_DISABLE_THINK_DFA  (1 << 1)
%define HTTP_CFG_DISABLE_TOOL_DFA   (1 << 2)
%define HTTP_CFG_INSTALL_SIGNALS    (1 << 3)
%define HTTP_CFG_PREFILL_THINK      (1 << 4)    ; Qwen3.8 template prefills <think>\n

; --- Parsed Request Flags & Endpoints ---
%define HTTP_EP_CHAT                1
%define HTTP_EP_COMPLETIONS         2

%define HTTP_REQF_STREAM            (1 << 0)
%define HTTP_REQF_INCLUDE_USAGE     (1 << 1)
%define HTTP_REQF_HAS_TOOLS         (1 << 2)
%define HTTP_REQF_HAS_SEED          (1 << 3)
%define HTTP_REQF_HAS_STOP          (1 << 4)
%define HTTP_REQF_HAS_MAX_TOKENS    (1 << 5)
%define HTTP_REQF_HAS_TEMP          (1 << 6)
%define HTTP_REQF_HAS_TOP_P         (1 << 7)
%define HTTP_REQF_PREFILLED_THINK   (1 << 8)    ; prompt ends with <think> -> start in HDFA_THINK
%define HTTP_REQF_HAS_PRES_PEN      (1 << 9)    ; request supplied presence_penalty

; --- Token Event Flags (HttpTokEvent.flags) ---
%define HTTP_TOK_DONE               (1 << 0)
%define HTTP_TOK_ERROR              (1 << 1)
%define HTTP_TOK_FINISH_LENGTH      (1 << 2)
%define HTTP_TOK_FINISH_STOP        (1 << 3)
%define HTTP_TOK_FINISH_TOOL_CALLS  (1 << 4)

; --- Connection States ---
%define HCONN_FREE                  0
%define HCONN_READ_HDR              1
%define HCONN_READ_BODY             2
%define HCONN_WAIT_GEN              3
%define HCONN_STREAMING             4
%define HCONN_WRITE_RESP            5

; --- Qwen3 Streaming DFA States ---
%define HDFA_CONTENT                0
%define HDFA_THINK                  1
%define HDFA_TOOL                   2

; --- Linux x86-64 Syscall Numbers & Kernel Constants ---
%ifndef SYS_read
%define SYS_read                    0
%endif
%ifndef SYS_write
%define SYS_write                   1
%endif
%ifndef SYS_close
%define SYS_close                   3
%endif
%ifndef SYS_mmap
%define SYS_mmap                    9
%endif
%ifndef SYS_munmap
%define SYS_munmap                  11
%endif
%ifndef SYS_rt_sigaction
%define SYS_rt_sigaction            13
%endif
%ifndef SYS_rt_sigreturn
%define SYS_rt_sigreturn            15
%endif
%ifndef SYS_socket
%define SYS_socket                  41
%endif
%ifndef SYS_sendto
%define SYS_sendto                  44
%endif
%ifndef SYS_shutdown
%define SYS_shutdown                48
%endif
%ifndef SYS_bind
%define SYS_bind                    49
%endif
%ifndef SYS_listen
%define SYS_listen                  50
%endif
%ifndef SYS_getsockname
%define SYS_getsockname             51
%endif
%ifndef SYS_setsockopt
%define SYS_setsockopt              54
%endif
%ifndef SYS_clock_gettime
%define SYS_clock_gettime           228
%endif
%ifndef SYS_epoll_wait
%define SYS_epoll_wait              232
%endif
%ifndef SYS_epoll_ctl
%define SYS_epoll_ctl               233
%endif
%ifndef SYS_accept4
%define SYS_accept4                 288
%endif
%ifndef SYS_eventfd2
%define SYS_eventfd2                290
%endif
%ifndef SYS_epoll_create1
%define SYS_epoll_create1           291
%endif
%ifndef PROT_RW
%define PROT_RW                     3
%endif
%ifndef MAP_PRIV_ANON
%define MAP_PRIV_ANON               0x22
%endif

%define HTTP_AF_INET                2
%define HTTP_SOCK_STREAM            1
%define HTTP_SOCK_NONBLOCK          0x800
%define HTTP_SOCK_CLOEXEC           0x80000
%define HTTP_SOL_SOCKET             1
%define HTTP_SO_REUSEADDR           2
%define HTTP_IPPROTO_TCP            6
%define HTTP_TCP_NODELAY            1
%define HTTP_MSG_NOSIGNAL           0x4000
%define HTTP_EPOLL_CLOEXEC          0x80000
%define HTTP_EPOLL_CTL_ADD          1
%define HTTP_EPOLL_CTL_DEL          2
%define HTTP_EPOLL_CTL_MOD          3
%define HTTP_EPOLLIN                0x1
%define HTTP_EPOLLOUT               0x4
%define HTTP_EPOLLERR               0x8
%define HTTP_EPOLLHUP               0x10
%define HTTP_EPOLLRDHUP             0x2000
%define HTTP_EFD_NONBLOCK           0x800
%define HTTP_EFD_CLOEXEC            0x80000
%define HTTP_CLOCK_REALTIME         0
%define HTTP_CLOCK_MONOTONIC        1
%define HTTP_SIGPIPE                13
%define HTTP_SIGINT                 2
%define HTTP_SIGTERM                15
%define HTTP_SA_RESTORER            0x04000000
%define HTTP_EAGAIN                 11
%define HTTP_EINTR                  4
%define HTTP_LOOPBACK_BE            0x0100007F
%define HTTP_EV_LISTEN              0xFFFF0001
%define HTTP_EV_TOKEFD              0xFFFF0002

; --- HttpServerConfig Struct (96 bytes) ---
%define HCFG_BIND_IPV4_BE           0
%define HCFG_PORT                   4
%define HCFG_MAX_CONNS              6
%define HCFG_MAX_BODY_BYTES         8
%define HCFG_HDR_TIMEOUT_MS         16
%define HCFG_BODY_TIMEOUT_MS        20
%define HCFG_MODEL_ID_PTR           24
%define HCFG_MODEL_ID_LEN           32
%define HCFG_FLAGS                  36
%define HCFG_API_KEY_PTR            40
%define HCFG_API_KEY_LEN            48
%define HCFG_RESERVED0              52
%define HCFG_ON_REQUEST             56
%define HCFG_ON_DETOKENIZE          64
%define HCFG_USER_DATA              72
%define HCFG_TOK_THINK_OPEN         80
%define HCFG_TOK_THINK_CLOSE        84
%define HCFG_TOK_TOOL_OPEN          88
%define HCFG_TOK_TOOL_CLOSE         92
%define HCFG_SIZE                   96

; --- HttpParsedReq Struct (160 bytes) ---
%define HREQ_CONN_IDX               0
%define HREQ_CONN_GEN               4
%define HREQ_ENDPOINT               8
%define HREQ_FLAGS                  12
%define HREQ_PROMPT_PTR             16
%define HREQ_PROMPT_LEN             24
%define HREQ_MODEL_PTR              32
%define HREQ_MODEL_LEN              40
%define HREQ_MAX_TOKENS             44
%define HREQ_TEMPERATURE            48
%define HREQ_TOP_P                  52
%define HREQ_TOP_K                  56
%define HREQ_N_STOP                 60
%define HREQ_SEED                   64
%define HREQ_STOP_PTRS              72
%define HREQ_STOP_LENS              104
%define HREQ_TOOLS_PTR              120
%define HREQ_TOOLS_LEN              128
%define HREQ_REQ_ID_NUM             132
%define HREQ_RAW_BODY_PTR           136
%define HREQ_RAW_BODY_LEN           144
%define HREQ_PRESENCE_PENALTY       152         ; f32 presence_penalty (default 0.0f)
%define HREQ_SIZE                   160

; --- HttpTokEvent Struct (64 bytes) ---
%define HTOK_CONN_IDX               0
%define HTOK_CONN_GEN               4
%define HTOK_TOKEN_ID               8
%define HTOK_FLAGS                  12
%define HTOK_PROMPT_TOKS            16
%define HTOK_COMPL_TOKS             20
%define HTOK_CACHED_TOKS            24
%define HTOK_TEXT_LEN               28
%define HTOK_TEXT                   32
%define HTOK_SIZE                   64

; --- HttpServerCtx Struct (256 bytes) ---
%define HSRV_ARENA_PTR              0
%define HSRV_ARENA_BYTES            8
%define HSRV_LISTEN_FD              16
%define HSRV_EPOLL_FD               20
%define HSRV_TOK_EFD                24
%define HSRV_REQ_EFD                28
%define HSRV_BOUND_PORT             32
%define HSRV_MAX_CONNS              34
%define HSRV_FLAGS                  36
%define HSRV_STOP_FLAG              40
%define HSRV_ACTIVE_CONNS           44
%define HSRV_MAX_BODY_BYTES         48
%define HSRV_HDR_TO_NS              56
%define HSRV_BODY_TO_NS             64
%define HSRV_CONNS_PTR              72
%define HSRV_REQ_RING_PTR           80
%define HSRV_TOK_RING_PTR           88
%define HSRV_REQ_HEAD               96
%define HSRV_REQ_TAIL               100
%define HSRV_TOK_HEAD               104
%define HSRV_TOK_TAIL               108
%define HSRV_ON_REQUEST             112
%define HSRV_ON_DETOKENIZE          120
%define HSRV_USER_DATA              128
%define HSRV_MODEL_ID_PTR           136
%define HSRV_MODEL_ID_LEN           144
%define HSRV_API_KEY_LEN            148
%define HSRV_API_KEY_PTR            152
%define HSRV_TOK_THINK_OPEN         160
%define HSRV_TOK_THINK_CLOSE        164
%define HSRV_TOK_TOOL_OPEN          168
%define HSRV_TOK_TOOL_CLOSE         172
%define HSRV_TOTAL_REQS             176
%define HSRV_TOTAL_TOKS             184
%define HSRV_TOTAL_TIMEOUTS         192
%define HSRV_TOTAL_BAD_REQS         200
%define HSRV_REQ_SEQ                208
%define HSRV_SIG_INSTALLED          216
%define HSRV_TOK_EFD_ARMED          220
%define HSRV_POISONED               224
%define HSRV_SIZE                   256

; --- Per-Connection Metadata Slot (640 bytes x 64 = 40 KiB; hottest scalars < 128 for disp8) ---
%define HC_FD                       0
%define HC_GEN                      4
%define HC_STATE                    8
%define HC_KEEP_ALIVE               12
%define HC_EPOLL_OUT                16          ; bit0=EPOLLOUT, bit1=MUTE_IN (contiguous w/ REQ_COUNT)
%define HC_REQ_COUNT                20
%define HC_HDR_LEN                  24          ; contiguous w/ HDR_END
%define HC_HDR_END                  28
%define HC_HDR_BUF                  32
%define HC_TX_PTR                   40          ; 40B _http_buf_grow desc (+0..+32)
%define HC_TX_CAP                   48
%define HC_TX_LEN                   56          ; 32B cleared by _http_conn_close (TX_LEN..TX_SENT)
%define HC_TX_DYN_PTR               64
%define HC_TX_DYN_CAP               72
%define HC_TX_SENT                  80
; --- Contiguous per-request zeroed region [88..247] (40 dwords, single rep stosd!) ---
%define HC_PER_REQ_START            88
%define HC_THINK_STATE              88
%define HC_ENDPOINT                 92
%define HC_IS_STREAM                96
%define HC_TOOL_LEN                 100
%define HC_UTF8_STATE               104         ; 8B aligned, contiguous w/ UTF8_PEND_LEN
%define HC_UTF8_PEND_LEN            108
%define HC_STOP_HOLD_LEN            112
%define HC_N_STOP                   116
%define HC_MODEL_LEN                120
%define HC_STOP_HIT                 124
%define HC_CHUNKED                  128
%define HC_INCLUDE_USAGE            132
%define HC_UTF8_PEND                136
%define HC_HAD_TOOLS                140
%define HC_TOOL_IDX                 144
%define HC_SSE_HDR_SENT             148
%define HC_ACC_CONT_LEN             152
%define HC_ACC_REAS_LEN             156
%define HC_ACC_TOOLS_LEN            160
%define HC_STOP_MAX_LEN             164
%define HC_CHK_STATE                168         ; 28B chunked parser block (+0,+4,+8,+16,+24)
%define HC_CHK_HEX_CNT              172
%define HC_CHK_REM                  176
%define HC_CHK_HEX_ACC              184
%define HC_CHK_SKIP_EXT             192
%define HC_REQ_ID_NUM               196
%define HC_CONTENT_LEN              200
%define HC_BODY_PTR                 208         ; 40B _http_buf_grow desc (+0..+32)
%define HC_BODY_CAP                 216
%define HC_BODY_LEN                 224
%define HC_BODY_DYN_PTR             232
%define HC_BODY_DYN_CAP             240
%define HC_PER_REQ_END              248
%define HC_PROMPT_PTR               248         ; 40B _http_buf_grow desc (+0..+32)
%define HC_PROMPT_CAP               256
%define HC_PROMPT_LEN               264
%define HC_PROMPT_DYN_PTR           272
%define HC_PROMPT_DYN_CAP           280
; --- Persistent slab pointers & fixed per-conn scratch ---
%define HC_HDR_START_NS             288
%define HC_BODY_START_NS            296
%define HC_CREATED_SEC              304
%define HC_RX_FAST                  312
%define HC_PROMPT_FAST              320
%define HC_TX_FAST                  328
%define HC_TOOL_BUF                 336
%define HC_ACC_CONT_PTR             344
%define HC_ACC_REAS_PTR             352
%define HC_ACC_TOOLS_PTR            360
%define HC_MODEL_BUF                368         ; u8[32]
%define HC_STOP_LENS                400         ; u32[4]
%define HC_STOP_BUF                 416         ; u8[4][32]
%define HC_STOP_HOLD                544         ; u8[96]
%define HC_SIZE                     640

; --- Stack BufWriter Struct (24 bytes: {ptr, cap, pos}) ---
%define BW_PTR                      0
%define BW_CAP                      8
%define BW_POS                      16
%define BW_SIZE                     24

; ============================================================================
; Static Signal State (32 bytes .bss)
; ============================================================================
section .bss
align 8
http_sig_stop_flag:     resq 1
http_sig_wake_efd:      resd 1
http_sig_pad0:          resd 1
http_sig_abort_ptrs:    resq 2      ; optional host-mapped GPU NVLink abort word VAs (0 = unused)

; ============================================================================
; Read-Only Data: Bjoern Hoehrmann 364B UTF-8 DFA + NUL-Terminated Templates
; ============================================================================
section .rodata
align 16

; Exact Bjoern Hoehrmann 364-byte UTF-8 DFA (256B class map + 108B transitions)
http_utf8d:
    times 128 db 0
    times 16  db 1
    times 16  db 9
    times 32  db 7
    db 8, 8
    times 30  db 2
    db 10
    times 12  db 3
    db 4, 3, 3, 11, 6, 6, 6, 5
    times 11  db 8
    db  0,12,24,36,60,96,84,12,12,12,48,72
    db 12,12,12,12,12,12,12,12,12,12,12,12
    db 12, 0,12,12,12,12,12, 0,12, 0,12,12
    db 12,24,12,12,12,12,12,24,12,24,12,12
    db 12,12,12,12,12,12,12,24,12,12,12,12
    db 12,24,12,12,12,12,12,12,12,24,12,12
    db 12,12,12,12,12,12,12,36,12,36,12,12
    db 12,36,12,12,12,12,12,36,12,36,12,12
    db 12,36,12,12,12,12,12,12,12,12,12,12

http_hex_digits:        db "0123456789abcdef"
http_def_model:         db "qwen3.8-27b", 0
http_def_model_len      equ 11
http_fffd:              db 0xEF, 0xBF, 0xBD, 0

align 8
http_f64_ten:           dq 0x4024000000000000   ; 10.0
http_f32_def_temp:      dd 0x3f333333           ; 0.7f
http_f32_one:           dd 0x3f800000           ; 1.0f

; Compact string-ID table indices (all < 128 for 3-byte push/pop!)
%define SID_ERR_400                 0
%define SID_ERR_413                 1
%define SID_ERR_401                 2
%define SID_ERR_404                 3
%define SID_ERR_405                 4
%define SID_ERR_408                 5
%define SID_ERR_503                 6
%define SID_RESP_OPT                7
%define SID_HDR_200_JSON            8
%define SID_HDR_200_SSE_KA          9
%define SID_HDR_200_SSE_CL          10
%define SID_KA_END                  11
%define SID_CL_END                  12
%define SID_K_INC_USAGE             13
%define SID_K_EN_THINK              14
%define SID_K_TEXT                  15
%define SID_K_NAME                  16
%define SID_K_ARGUMENTS             17
%define SID_K_FUNCTION              18
%define SID_TCALL_OPEN              19
%define SID_TCALL_MID               20
%define SID_TCALL_CLOSE             21
%define SID_IM_SYS                  22
%define SID_IM_USR                  23
%define SID_IM_ASST                 24
%define SID_THINK_OPEN_NL           25
%define SID_IM_END_NL               26
%define SID_TOOLS_HDR               27
%define SID_TOOLS_FTR               28
%define SID_TRESP_OPEN              29
%define SID_TRESP_CLOSE             30
%define SID_MODELS_P1               31
%define SID_MODELS_P2               32
%define SID_SSE_DATA_P1             33
%define SID_SSE_CMPL_P1             34
%define SID_NS_DATA_P1              35
%define SID_NS_CMPL_P1              36
%define SID_SSE_OBJ_CHAT            37
%define SID_SSE_OBJ_CMPL            38
%define SID_J_MODEL                 39
%define SID_J_CH_DELTA_C            40
%define SID_J_CH_DELTA_R            41
%define SID_J_CH_DELTA_T            42
%define SID_J_CH_TEXT               43
%define SID_J_CH_FIN_NULL           44
%define SID_J_CH_TEXT_FIN_NULL      45
%define SID_J_CH_TOOL_END           46
%define SID_J_CH_DONE_D             47
%define SID_J_CH_DONE_T             48
%define SID_J_CH_DONE_END           49
%define SID_J_USAGE_SSE_CH          50
%define SID_J_USAGE_NS              51
%define SID_J_U_COMP                52
%define SID_J_U_TOT                 53
%define SID_J_U_DET                 54
%define SID_J_U_SSE_END             55
%define SID_J_U_NS_END              56
%define SID_SSE_DONE_CHUNK          57
%define SID_FIN_STOP                58
%define SID_FIN_LENGTH              59
%define SID_FIN_TOOLS               60
%define SID_TC_P1                   61
%define SID_TC_P2                   62
%define SID_TC_P3                   63
%define SID_TC_P4                   64
%define SID_TC_P5                   65
%define SID_NS_CHAT_OBJ             66
%define SID_NS_CHAT_MSG             67
%define SID_NS_CHAT_REAS            68
%define SID_NS_CHAT_TOOLS           69
%define SID_NS_CHAT_FIN             70
%define SID_NS_CMPL_OBJ             71
%define SID_NS_CMPL_TXT             72
%define SID_NS_CMPL_FIN             73
%define SID_NS_CH_CLOSE             74
%define SID_EMPTY_OBJ               75
%define SID_CRLF                    76
%define SID_QUOTE                   77
%define SID_RBRACK                  78
%define SID_T_METHODS               79
%define SID_T_PATHS                 80
%define SID_T_HDRS                  81
%define SID_T_TOP_KEYS              82
%define SID_T_ROLES                 83
%define SID_T_MSG_KEYS              84
%define SID_T_CONN_VALS             85
%define SID_K_IMAGE_URL             86
%define SID_IMG_TAG                 87
%define SID_ERR_503_POISON          88
%define SID_THINK_EMPTY             89

; Static NUL-terminated HTTP responses (exact Content-Length verified!)
http_str_base:
http_resp_options:
    db "HTTP/1.1 204 No Content", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10
    db "Access-Control-Allow-Methods: GET, POST, OPTIONS", 13, 10
    db "Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key", 13, 10
    db "Access-Control-Max-Age: 86400", 13, 10
    db "Content-Length: 0", 0

http_resp_health_body:  db '{"status":"ok"}', 0
http_hdr_200_json:      db "HTTP/1.1 200 OK", 13, 10, "Content-Type: application/json", 13, 10, "Access-Control-Allow-Origin: *", 13, 10, "Content-Length: ", 0
http_hdr_200_sse_ka:
    db "HTTP/1.1 200 OK", 13, 10, "Content-Type: text/event-stream", 13, 10
    db "Cache-Control: no-cache", 13, 10, "Access-Control-Allow-Origin: *", 13, 10
    db "Transfer-Encoding: chunked", 13, 10, "Connection: keep-alive", 13, 10, 13, 10, 0
http_hdr_200_sse_cl:
    db "HTTP/1.1 200 OK", 13, 10, "Content-Type: text/event-stream", 13, 10
    db "Cache-Control: no-cache", 13, 10, "Access-Control-Allow-Origin: *", 13, 10
    db "Transfer-Encoding: chunked", 13, 10, "Connection: close", 13, 10, 13, 10, 0
http_ka_end:            db 13, 10, "Connection: keep-alive", 13, 10, 13, 10, 0
http_cl_end:            db 13, 10, "Connection: close", 13, 10, 13, 10, 0

http_err_400:
    db "HTTP/1.1 400 Bad Request", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 60", 13, 10, 13, 10
    db '{"error":{"message":"Bad request","type":"invalid_request"}}', 0
http_err_401:
    db "HTTP/1.1 401 Unauthorized", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 64", 13, 10, 13, 10
    db '{"error":{"message":"Invalid API key","type":"invalid_api_key"}}', 0
http_err_404:
    db "HTTP/1.1 404 Not Found", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 52", 13, 10, 13, 10
    db '{"error":{"message":"Not found","type":"not_found"}}', 0
http_err_405:
    db "HTTP/1.1 405 Method Not Allowed", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 63", 13, 10, 13, 10
    db '{"error":{"message":"Method not allowed","type":"invalid_req"}}', 0
http_err_408:
    db "HTTP/1.1 408 Request Timeout", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 56", 13, 10, 13, 10
    db '{"error":{"message":"Request timeout","type":"timeout"}}', 0
http_err_413:
    db "HTTP/1.1 413 Payload Too Large", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 60", 13, 10, 13, 10
    db '{"error":{"message":"Payload too large","type":"too_large"}}', 0
http_err_503:
    db "HTTP/1.1 503 Service Unavailable", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 53", 13, 10, 13, 10
    db '{"error":{"message":"Engine busy","type":"overload"}}', 0
http_err_503_poison:
    db "HTTP/1.1 503 Service Unavailable", 13, 10, "Content-Type: application/json", 13, 10
    db "Access-Control-Allow-Origin: *", 13, 10, "Connection: close", 13, 10
    db "Content-Length: 105", 13, 10, 13, 10
    db '{"error":{"message":"GPU wait timed out; server is poisoned and requires restart","type":"server_error"}}', 0

; Compact NUL-separated string tables (terminated by double NUL) for _http_str_idx!
t_methods:              db "GET", 0, "POST", 0, "OPTIONS", 0, 0
t_paths:                db "/health", 0, "/v1/models", 0, "/v1/chat/completions", 0, "/v1/completions", 0, 0
t_hdrs:                 db "content-length", 0, "transfer-encoding", 0, "connection", 0, "authorization", 0, "x-api-key", 0, 0
t_top_keys:             db "messages", 0, "prompt", 0, "model", 0, "stream", 0, "stream_options", 0
                        db "max_tokens", 0, "max_completion_tokens", 0, "temperature", 0, "top_p", 0
                        db "top_k", 0, "seed", 0, "stop", 0, "tools", 0
                        db "enable_thinking", 0, "start_in_think", 0, "chat_template_kwargs", 0
                        db "presence_penalty", 0, 0
t_roles:                db "system", 0, "developer", 0, "assistant", 0, "tool", 0, 0
t_msg_keys:             db "role", 0, "content", 0, "tool_calls", 0, 0
align 4
http_def_toks:          dd HTTP_TOK_THINK_OPEN_DEF, HTTP_TOK_THINK_CLOSE_DEF, HTTP_TOK_TOOL_OPEN_DEF, HTTP_TOK_TOOL_CLOSE_DEF
t_conn_vals:            db "close", 0, "keep-alive", 0, 0

s_v_chunked:            db "chunked", 0
s_v_bearer:             db "bearer ", 0
s_k_inc_usage:          db "include_usage", 0
s_k_en_think:           db "enable_thinking", 0
s_k_text:               db "text", 0
s_k_name:               db "name", 0
s_k_arguments:          db "arguments", 0
s_k_function:           db "function", 0
s_tcall_open:           db "<tool_call>", 10, '{"name":', 0
s_tcall_mid:            db ',"arguments":', 0
s_tcall_close:          db '}', 10, "</tool_call>", 10, 0

s_im_start_sys:         db "<|im_start|>system", 10, 0
s_im_start_usr:         db "<|im_start|>user", 10, 0
s_im_start_asst:        db "<|im_start|>assistant", 10, 0
s_think_open_nl:        db "<think>", 10, 0
s_think_empty:          db "<think>", 10, 10, "</think>", 10, 10, 0
s_im_end_nl:            db "<|im_end|>", 10, 0
s_tools_hdr:            db 10, 10, "# Tools", 10, "<tools>", 10, 0
s_tools_ftr:            db 10, "</tools>", 10, 10, 'For each function call, return a json object within <tool_call></tool_call> tags:', 10, '<tool_call>', 10, '{"name": "<function-name>", "arguments": {<args-json-object>}}', 10, "</tool_call>", 0
s_tresp_open:           db "<tool_response>", 10, 0
s_tresp_close:          db 10, "</tool_response>", 0

s_models_p1:            db '{"object":"list","data":[{"id":"', 0
s_models_p2:            db '","object":"model","created":1700000000,"owned_by":"voltasm"}]}', 0
s_sse_data_p1:          db 'data: {"id":"chatcmpl-', 0
s_sse_cmpl_p1:          db 'data: {"id":"cmpl-', 0
s_sse_obj_chat:         db '","object":"chat.completion.chunk","created":', 0
s_sse_obj_cmpl:         db '","object":"text_completion","created":', 0
s_j_model:              db ',"model":"', 0
s_j_ch_delta_c:         db '","choices":[{"index":0,"delta":{"content":"', 0
s_j_ch_delta_r:         db '","choices":[{"index":0,"delta":{"reasoning_content":"', 0
s_j_ch_delta_t:         db '","choices":[{"index":0,"delta":{"tool_calls":[', 0
s_j_ch_text:            db '","choices":[{"index":0,"text":"', 0
s_j_ch_fin_null:        db '"},"finish_reason":null}]}', 10, 10, 0
s_j_ch_text_fin_null:   db '","finish_reason":null}]}', 10, 10, 0
s_j_ch_tool_end:        db ']},"finish_reason":null}]}', 10, 10, 0
s_j_ch_done_d:          db '","choices":[{"index":0,"delta":{},"finish_reason":"', 0
s_j_ch_done_t:          db '","choices":[{"index":0,"text":"","finish_reason":"', 0
s_j_ch_done_end:        db '"}]}', 10, 10, 0
s_j_usage_sse_ch:       db '","choices":[],"usage":{"prompt_tokens":', 0
s_j_usage_ns:           db ',"usage":{"prompt_tokens":', 0
s_j_u_comp:             db ',"completion_tokens":', 0
s_j_u_tot:              db ',"total_tokens":', 0
s_j_u_det:              db ',"prompt_tokens_details":{"cached_tokens":', 0
s_j_u_sse_end:          db '}}}', 10, 10, 0
s_j_u_ns_end:           db '}}}', 0
s_sse_done_chunk:       db "e", 13, 10, "data: [DONE]", 10, 10, 13, 10, "0", 13, 10, 13, 10, 0
s_fin_stop:             db "stop", 0
s_fin_length:           db "length", 0
s_fin_tools:            db "tool_calls", 0
s_tc_p1:                db '{"index":', 0
s_tc_p2:                db ',"id":"call_', 0
s_tc_p3:                db '","type":"function","function":{"name":"', 0
s_tc_p4:                db '","arguments":"', 0
s_tc_p5:                db '"}}', 0
s_ns_chat_obj:          db '","object":"chat.completion","created":', 0
s_ns_chat_msg:          db '","choices":[{"index":0,"message":{"role":"assistant","content":"', 0
s_ns_chat_reas:         db '","reasoning_content":"', 0
s_ns_chat_tools:        db ',"tool_calls":[', 0
s_ns_chat_fin:          db '},"finish_reason":"', 0
s_ns_cmpl_obj:          db '","object":"text_completion","created":', 0
s_ns_cmpl_txt:          db '","choices":[{"index":0,"text":"', 0
s_ns_cmpl_fin:          db '","finish_reason":"', 0
s_ns_ch_close:          db '"}]', 0
s_empty_obj:            db "{}", 0
s_crlf:                 db 13, 10, 0
s_quote:                db '"', 0
s_rbrack:               db "]", 0
s_k_image_url:          db "image_url", 0
s_img_tag:              db "<image>", 0

align 2
http_str_offs:
    dw http_err_400 - http_str_base, http_err_413 - http_str_base, http_err_401 - http_str_base
    dw http_err_404 - http_str_base, http_err_405 - http_str_base, http_err_408 - http_str_base
    dw http_err_503 - http_str_base, http_resp_options - http_str_base, http_hdr_200_json - http_str_base
    dw http_hdr_200_sse_ka - http_str_base, http_hdr_200_sse_cl - http_str_base
    dw http_ka_end - http_str_base, http_cl_end - http_str_base
    dw s_k_inc_usage - http_str_base, s_k_en_think - http_str_base, s_k_text - http_str_base
    dw s_k_name - http_str_base, s_k_arguments - http_str_base, s_k_function - http_str_base
    dw s_tcall_open - http_str_base, s_tcall_mid - http_str_base, s_tcall_close - http_str_base
    dw s_im_start_sys - http_str_base, s_im_start_usr - http_str_base, s_im_start_asst - http_str_base
    dw s_think_open_nl - http_str_base, s_im_end_nl - http_str_base
    dw s_tools_hdr - http_str_base, s_tools_ftr - http_str_base
    dw s_tresp_open - http_str_base, s_tresp_close - http_str_base
    dw s_models_p1 - http_str_base, s_models_p2 - http_str_base
    dw s_sse_data_p1 - http_str_base, s_sse_cmpl_p1 - http_str_base
    dw (s_sse_data_p1 + 6) - http_str_base, (s_sse_cmpl_p1 + 6) - http_str_base
    dw s_sse_obj_chat - http_str_base, s_sse_obj_cmpl - http_str_base
    dw s_j_model - http_str_base, s_j_ch_delta_c - http_str_base, s_j_ch_delta_r - http_str_base
    dw s_j_ch_delta_t - http_str_base, s_j_ch_text - http_str_base
    dw s_j_ch_fin_null - http_str_base, s_j_ch_text_fin_null - http_str_base
    dw s_j_ch_tool_end - http_str_base, s_j_ch_done_d - http_str_base
    dw s_j_ch_done_t - http_str_base, s_j_ch_done_end - http_str_base
    dw s_j_usage_sse_ch - http_str_base, s_j_usage_ns - http_str_base
    dw s_j_u_comp - http_str_base, s_j_u_tot - http_str_base, s_j_u_det - http_str_base
    dw s_j_u_sse_end - http_str_base, s_j_u_ns_end - http_str_base
    dw s_sse_done_chunk - http_str_base, s_fin_stop - http_str_base
    dw s_fin_length - http_str_base, s_fin_tools - http_str_base
    dw s_tc_p1 - http_str_base, s_tc_p2 - http_str_base, s_tc_p3 - http_str_base
    dw s_tc_p4 - http_str_base, s_tc_p5 - http_str_base
    dw s_ns_chat_obj - http_str_base, s_ns_chat_msg - http_str_base, s_ns_chat_reas - http_str_base
    dw s_ns_chat_tools - http_str_base, s_ns_chat_fin - http_str_base
    dw s_ns_cmpl_obj - http_str_base, s_ns_cmpl_txt - http_str_base, s_ns_cmpl_fin - http_str_base
    dw s_ns_ch_close - http_str_base, s_empty_obj - http_str_base
    dw s_crlf - http_str_base, s_quote - http_str_base, s_rbrack - http_str_base
    dw t_methods - http_str_base, t_paths - http_str_base, t_hdrs - http_str_base
    dw t_top_keys - http_str_base, t_roles - http_str_base, t_msg_keys - http_str_base
    dw t_conn_vals - http_str_base, s_k_image_url - http_str_base, s_img_tag - http_str_base
    dw http_err_503_poison - http_str_base, s_think_empty - http_str_base

; ============================================================================
; Code Section (Compact Pure x86-64 NASM, < 16 KiB .text)
; ============================================================================
section .text

; ============================================================================
; 1. Signal Handler, Syscall Wrappers, UTF-8 DFA, Constant-Time Auth & Escaper
; ============================================================================

_http_sig_handler:
    mov     qword [rel http_sig_stop_flag], 1
    ; Async-signal-safe wakeup for any GPU SM70 NVLink P2P spin-wait watchdog
    mov     rax, [rel http_sig_abort_ptrs]
    test    rax, rax
    jz      .hsh_ab1
    mov     dword [rax], 1
.hsh_ab1:
    mov     rax, [rel http_sig_abort_ptrs + 8]
    test    rax, rax
    jz      .hsh_wake
    mov     dword [rax], 1
.hsh_wake:
    sfence
    mov     edi, [rel http_sig_wake_efd]
    jmp     _http_efd_wake

_http_sig_restorer:
    push    byte SYS_rt_sigreturn
    pop     rax
    syscall

; INTERNAL: _http_mmap_anon(size [rdi]) -> rax (ptr or >= -4095 err)
_http_mmap_anon:
    mov     rsi, rdi
    xor     edi, edi
    push    byte PROT_RW
    pop     rdx
    push    byte MAP_PRIV_ANON
    pop     r10
    push    byte -1
    pop     r8
    xor     r9d, r9d
    push    byte SYS_mmap
    pop     rax
    syscall
    ret

; INTERNAL: _http_munmap_pair(pair_ptr [rdi = &{ptr, cap}])
_http_munmap_pair:
    mov     rsi, [rdi + 8]
    mov     rdi, [rdi]
    test    rdi, rdi
    jz      .mp_dn
    push    byte SYS_munmap
    pop     rax
    syscall
.mp_dn:
    ret

; INTERNAL: _http_now_ns() -> rax (CLOCK_MONOTONIC ns)
_http_now_ns:
    push    byte HTTP_CLOCK_MONOTONIC
    pop     rdi
    call    _http_clock_get
    imul    rax, rax, 1000000000
    add     rax, rdx
    ret

; INTERNAL: _http_now_sec() -> rax (CLOCK_REALTIME sec)
_http_now_sec:
    xor     edi, edi
_http_clock_get:
    sub     rsp, 24
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]
    mov     rdx, [rsp + 8]
    add     rsp, 24
    ret

; int32_t http_utf8_validate(const uint8_t *buf [rdi], uint64_t len [rsi]) -> eax (1 valid, 0 invalid)
http_utf8_validate:
    xor     eax, eax
    lea     r8, [rel http_utf8d]
    xor     ecx, ecx
.uv_lp:
    cmp     rcx, rsi
    jae     .uv_end
    movzx   edx, byte [rdi + rcx]
    movzx   edx, byte [r8 + rdx]
    add     eax, edx
    movzx   eax, byte [r8 + 256 + rax]
    cmp     eax, 12
    je      .uv_bad
    inc     rcx
    jmp     .uv_lp
.uv_end:
    test    eax, eax
    jnz     .uv_bad
    mov     eax, 1
    ret
.uv_bad:
    xor     eax, eax
    ret

; int32_t http_ct_memeq(const uint8_t *a [rdi], uint64_t alen [rsi],
;                       const uint8_t *b [rdx], uint64_t blen [rcx]) -> eax (1 eq, 0 diff)
http_ct_memeq:
    mov     rax, rsi
    xor     rax, rcx
    test    rcx, rcx
    jz      .ct_fin
    xor     r8d, r8d
.ct_lp:
    cmp     r8, rcx
    jae     .ct_fin
    xor     r9d, r9d
    cmp     r8, rsi
    jae     .ct_oob
    movzx   r9d, byte [rdi + r8]
.ct_oob:
    movzx   r10d, byte [rdx + r8]
    xor     r9d, r10d
    or      rax, r9
    inc     r8
    jmp     .ct_lp
.ct_fin:
    test    rax, rax
    sete    al
    movzx   eax, al
    ret

; INTERNAL: _http_strlen(s [rdi]) -> rax
_http_strlen:
    xor     eax, eax
    test    rdi, rdi
    jz      .hsl_done
.hsl_lp:
    cmp     byte [rdi + rax], 0
    je      .hsl_done
    inc     rax
    jmp     .hsl_lp
.hsl_done:
    ret

; INTERNAL: _http_streq_cstr(a [rdi], alen [rsi], cstr [rdx]) -> eax (1 eq, 0 ne); preserves r10/r11
; INTERNAL: _http_streq_ci_cstr(a [rdi], alen [rsi], lower_cstr [rdx]) -> eax (1 eq, 0 ne); preserves r10/r11
_http_streq_cstr:
    push    r10
    xor     r10d, r10d
    jmp     _http_streq_core
_http_streq_ci_cstr:
    push    r10
    mov     r10d, 1
_http_streq_core:
    xor     ecx, ecx
.sc_lp:
    movzx   r8d, byte [rdx + rcx]
    test    r8b, r8b
    jz      .sc_end
    cmp     rcx, rsi
    jae     .sc_no
    movzx   eax, byte [rdi + rcx]
    test    r10d, r10d
    jz      .sc_cmp
    lea     r9d, [eax - 'A']
    cmp     r9d, 26
    jae     .sc_cmp
    add     eax, 32
.sc_cmp:
    cmp     al, r8b
    jne     .sc_no
    inc     rcx
    jmp     .sc_lp
.sc_end:
    cmp     rcx, rsi
    sete    al
    movzx   eax, al
    pop     r10
    ret
.sc_no:
    xor     eax, eax
    pop     r10
    ret

; INTERNAL: _http_efd_wake(efd [edi])
_http_efd_wake:
    test    edi, edi
    js      .ew_dn
    sub     rsp, 16
    mov     qword [rsp], 1
    mov     rsi, rsp
    push    byte 8
    pop     rdx
    push    byte SYS_write
    pop     rax
    syscall
    add     rsp, 16
.ew_dn:
    ret

; INTERNAL: _http_epoll_ctl(epfd [edi], op [esi], fd [edx], events [ecx], tag [r8d]) -> rax
_http_epoll_ctl:
    sub     rsp, 24
    mov     [rsp + 0], ecx
    mov     [rsp + 4], r8d
    and     dword [rsp + 8], 0
    mov     r10, rsp
    mov     eax, SYS_epoll_ctl
    syscall
    add     rsp, 24
    ret

; INTERNAL: _http_str_idx_ex/_ci(s [rdi], slen [rsi], table_sid [edx]) -> eax (idx or -1)
_http_str_idx_ex:
    xor     ecx, ecx
    jmp     _http_str_idx
_http_str_idx_ci:
    push    byte 1
    pop     rcx
_http_str_idx:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     esi, edx
    call    _http_str_ptr
    mov     r13, rsi
    mov     r14d, ecx
    xor     r15d, r15d
.si_lp:
    cmp     byte [r13], 0
    je      .si_nf
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    test    r14d, r14d
    jnz     .si_ci
    call    _http_streq_cstr
    jmp     .si_chk
.si_ci:
    call    _http_streq_ci_cstr
.si_chk:
    test    eax, eax
    jnz     .si_hit
    mov     rdi, r13
    call    _http_strlen
    lea     r13, [r13 + rax + 1]
    inc     r15d
    jmp     .si_lp
.si_hit:
    mov     eax, r15d
    jmp     .si_out
.si_nf:
    mov     eax, -1
.si_out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_memcpy(dst [rdi], src [rsi], len [rdx])
_http_memcpy:
    test    rdx, rdx
    jz      .hmc_done
    cld
    mov     rcx, rdx
    shr     rcx, 3
    rep     movsq
    mov     rcx, rdx
    and     rcx, 7
    rep     movsb
.hmc_done:
    ret

; uint64_t http_json_escape(char *dst [rdi], uint64_t dst_cap [rsi],
;                           const uint8_t *src [rdx], uint64_t src_len [rcx]) -> rax written
http_json_escape:
    xor     r8d, r8d
    xor     r9d, r9d
    lea     r11, [rel http_hex_digits]
.je_lp:
    cmp     r9, rcx
    jae     .je_done
    movzx   eax, byte [rdx + r9]
    cmp     al, '"'
    je      .je_esc2
    cmp     al, '\'
    je      .je_esc2
    cmp     al, 0x20
    jb      .je_ctrl
    cmp     r8, rsi
    jae     .je_done
    mov     [rdi + r8], al
    inc     r8
    jmp     .je_next
.je_ctrl:
    cmp     al, 14
    jae     .je_u00
    lea     r10, [rel .je_ctbl]
    movzx   r10d, byte [r10 + rax]
    test    r10b, r10b
    jz      .je_u00
    mov     al, r10b
    jmp     .je_esc2
section .rodata
.je_ctbl:
    db 0, 0, 0, 0, 0, 0, 0, 0, 'b', 't', 'n', 0, 'f', 'r'
section .text
.je_u00:
    lea     r10, [r8 + 6]
    cmp     r10, rsi
    ja      .je_done
    mov     dword [rdi + r8], 0x3030755C ; "\u00" LE
    mov     r10d, eax
    shr     r10d, 4
    mov     r10b, [r11 + r10]
    mov     [rdi + r8 + 4], r10b
    and     eax, 15
    mov     al, [r11 + rax]
    mov     [rdi + r8 + 5], al
    add     r8, 6
    jmp     .je_next
.je_esc2:
    lea     r10, [r8 + 2]
    cmp     r10, rsi
    ja      .je_done
    mov     byte [rdi + r8], '\'
    mov     [rdi + r8 + 1], al
    add     r8, 2
.je_next:
    inc     r9
    jmp     .je_lp
.je_done:
    mov     rax, r8
    ret

; INTERNAL: _http_u64_to_base(dst [rdi], val [rsi], base [edx: 10 or 16]) -> rax len
_http_u64_to_base:
    sub     rsp, 32
    mov     rax, rsi
    mov     ecx, edx
    lea     r10, [rel http_hex_digits]
    lea     r8, [rsp + 24]
    mov     r9, r8
.ub_lp:
    xor     edx, edx
    div     rcx
    mov     dl, [r10 + rdx]
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .ub_lp
    mov     rdx, r9
    sub     rdx, r8
    mov     rsi, r8
    push    rdx
    call    _http_memcpy
    pop     rax
    add     rsp, 32
    ret

; ============================================================================
; 2. Compact BufWriter & TX Append Helpers (Minimizes .text dramatically!)
; ============================================================================

; INTERNAL: _http_bw_init(bw [rdi], ptr [rsi], cap [rdx]) -> preserves rdi=bw!
_http_bw_init:
    mov     [rdi + BW_PTR], rsi
    mov     [rdi + BW_CAP], rdx
    and     qword [rdi + BW_POS], 0
    ret

; INTERNAL: _http_bw_app(bw [rdi], src [rsi], len [rdx])
_http_bw_app:
    mov     rax, [rdi + BW_POS]
    mov     rcx, [rdi + BW_CAP]
    cmp     rax, rcx
    jae     .bwa_done
    sub     rcx, rax
    cmp     rdx, rcx
    cmova   rdx, rcx
    test    rdx, rdx
    jz      .bwa_done
    push    rdi
    push    rdx
    mov     rdi, [rdi + BW_PTR]
    add     rdi, rax
    call    _http_memcpy
    pop     rdx
    pop     rdi
    add     [rdi + BW_POS], rdx
.bwa_done:
    ret

; INTERNAL: _http_str_ptr(sid [esi]) -> rsi (ptr); preserves rdi,rcx,rdx,r8..r15
_http_str_ptr:
    lea     rax, [rel http_str_offs]
    movzx   eax, word [rax + rsi*2]
    lea     rsi, [rel http_str_base]
    add     rsi, rax
    ret

; INTERNAL: _http_bw_s(bw [rdi], sid [esi]) -> preserves rdi=bw!
_http_bw_s:
    call    _http_str_ptr
_http_bw_cstr:
    push    rdi
    push    rsi
    mov     rdi, rsi
    call    _http_strlen
    mov     rdx, rax
    pop     rsi
    pop     rdi
    jmp     _http_bw_app

; INTERNAL: _http_bw_u64(bw [rdi], val [rsi])
_http_bw_u64:
    sub     rsp, 40
    mov     [rsp + 24], rdi
    mov     rdi, rsp
    mov     edx, 10
    call    _http_u64_to_base
    mov     rdi, [rsp + 24]
    mov     rsi, rsp
    mov     rdx, rax
    call    _http_bw_app
    add     rsp, 40
    ret

; INTERNAL: _http_bw_jstr(bw [rdi], src [rsi], len [rdx])
_http_bw_jstr:
    mov     rax, [rdi + BW_POS]
    mov     rcx, [rdi + BW_CAP]
    cmp     rax, rcx
    jae     .bwj_done
    push    rdi
    mov     r8, rdi
    mov     rdi, [r8 + BW_PTR]
    add     rdi, rax
    sub     rcx, rax
    mov     r9, rdx
    mov     rdx, rsi
    mov     rsi, rcx
    mov     rcx, r9
    call    http_json_escape
    pop     rdi
    add     [rdi + BW_POS], rax
.bwj_done:
    ret

; INTERNAL: _http_conn_ptr(srv [rdi], idx [esi]) -> rax
_http_conn_ptr:
    mov     eax, esi
    imul    rax, rax, HC_SIZE
    add     rax, [rdi + HSRV_CONNS_PTR]
    ret

; INTERNAL: _http_tx_append(conn [rdi], src [rsi], len [rdx]) -> eax (0 ok, -1 oom)
_http_tx_append:
    test    rdx, rdx
    jz      .ta_ok
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx

    mov     rax, [rbx + HC_TX_LEN]
    add     rax, r13
    jc      .ta_fail
    cmp     rax, [rbx + HC_TX_CAP]
    jbe     .ta_copy

    mov     rdx, [rbx + HC_TX_LEN]
    mov     rsi, [rbx + HC_TX_SENT]
    sub     rdx, rsi
    test    rsi, rsi
    jz      .ta_chk_g
    mov     rdi, [rbx + HC_TX_PTR]
    add     rsi, rdi
    cld
    mov     rcx, rdx
    rep     movsb
    mov     [rbx + HC_TX_LEN], rdx
    and     qword [rbx + HC_TX_SENT], 0
.ta_chk_g:
    lea     rax, [rdx + r13]
    cmp     rax, [rbx + HC_TX_CAP]
    jbe     .ta_copy
    mov     rcx, [rbx + HC_TX_CAP]
.ta_grow:
    shl     rcx, 1
    cmp     rcx, rax
    jb      .ta_grow
    cmp     rcx, 16777216
    ja      .ta_fail
    lea     rdi, [rbx + HC_TX_PTR]
    mov     rsi, rcx
    call    _http_buf_grow
    test    eax, eax
    js      .ta_fail

.ta_copy:
    mov     rdi, [rbx + HC_TX_PTR]
    add     rdi, [rbx + HC_TX_LEN]
    mov     rsi, r12
    mov     rdx, r13
    call    _http_memcpy
    add     [rbx + HC_TX_LEN], r13
    mov     rdi, rbx
    pop     r13
    pop     r12
    pop     rbx
.ta_ok:
    xor     eax, eax
    ret
.ta_fail:
    mov     rdi, rbx
    pop     r13
    pop     r12
    pop     rbx
    mov     eax, -1
    ret

; INTERNAL: _http_setsockopt_one(fd [edi], level [esi], opt [edx])
_http_setsockopt_one:
    sub     rsp, 16
    mov     dword [rsp], 1
    mov     r10, rsp
    mov     r8d, 4
    push    byte SYS_setsockopt
    pop     rax
    syscall
    add     rsp, 16
    ret

; INTERNAL: _http_buf_grow(desc [rdi={ptr,cap,len,dyn_ptr,dyn_cap}], new_cap [rsi], copy_len [rdx]) -> eax (0 ok, -1 err)
_http_buf_grow:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    add     rsi, 4095
    and     rsi, ~4095
    mov     r12, rsi
    mov     r13, rdx
    mov     rdi, r12
    call    _http_mmap_anon
    cmp     rax, -4095
    jae     .bg_err
    push    rax
    test    r13, r13
    jz      .bg_nc
    mov     rdi, rax
    mov     rsi, [rbx + 0]
    mov     rdx, r13
    call    _http_memcpy
.bg_nc:
    lea     rdi, [rbx + 24]
    call    _http_munmap_pair
    pop     rax
    mov     [rbx + 0], rax
    mov     [rbx + 8], r12
    mov     [rbx + 24], rax
    mov     [rbx + 32], r12
    xor     eax, eax
    jmp     .bg_ret
.bg_err:
    mov     eax, -1
.bg_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_build_200_hdr(bw [rdi], body_len [rsi], keep_alive [edx]) -> preserves rdi=bw!
_http_build_200_hdr:
    push    rsi
    push    rdx
    push    byte SID_HDR_200_JSON
    pop     rsi
    call    _http_bw_s
    pop     rdx
    pop     rsi
    push    rdx
    call    _http_bw_u64
    pop     rdx
    push    byte SID_KA_END
    pop     rsi
    test    edx, edx
    jnz     .b2h_e
    inc     esi                         ; SID_CL_END = SID_KA_END + 1
.b2h_e:
    jmp     _http_bw_s

; INTERNAL: _http_tx_s(conn [rdi], sid [esi]) -> preserves rdi=conn!
_http_tx_s:
    call    _http_str_ptr
_http_tx_cstr:
    push    rdi
    push    rsi
    mov     rdi, rsi
    call    _http_strlen
    mov     rdx, rax
    pop     rsi
    pop     rdi
    jmp     _http_tx_append

; INTERNAL: _http_tx_jstr(conn [rdi], src [rsi], len [rdx])
_http_tx_jstr:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 512
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
.tj_lp:
    test    r13, r13
    jz      .tj_done
    mov     rcx, 80
    cmp     r13, rcx
    cmovb   rcx, r13
    mov     rdi, rsp
    mov     esi, 512
    mov     rdx, r12
    push    rcx
    call    http_json_escape
    mov     rdi, rbx
    lea     rsi, [rsp + 8]
    mov     rdx, rax
    call    _http_tx_append
    pop     rcx
    add     r12, rcx
    sub     r13, rcx
    jmp     .tj_lp
.tj_done:
    mov     rdi, rbx
    add     rsp, 512
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_conn_free_req_dyn(conn [rdi])
_http_conn_free_req_dyn:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rbx + HC_BODY_DYN_PTR]
    call    _http_munmap_pair
    lea     rdi, [rbx + HC_PROMPT_DYN_PTR]
    call    _http_munmap_pair
    cld
    xor     eax, eax
    lea     rdi, [rbx + HC_PER_REQ_START]
    mov     ecx, (HC_PER_REQ_END - HC_PER_REQ_START) / 4
    rep     stosd
    mov     [rbx + HC_PROMPT_LEN], rax
    mov     [rbx + HC_PROMPT_DYN_PTR], rax
    mov     [rbx + HC_PROMPT_DYN_CAP], rax
    mov     rax, [rbx + HC_RX_FAST]
    mov     [rbx + HC_BODY_PTR], rax
    mov     qword [rbx + HC_BODY_CAP], HTTP_RX_FAST_SZ
    mov     rax, [rbx + HC_PROMPT_FAST]
    mov     [rbx + HC_PROMPT_PTR], rax
    mov     qword [rbx + HC_PROMPT_CAP], HTTP_PROMPT_FAST_SZ
    mov     rdi, rbx
    pop     rbx
    ret

; INTERNAL: _http_conn_close(srv [rdi], conn_idx [esi])
_http_conn_close:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12d, esi
    call    _http_conn_ptr
    mov     r13, rax
    mov     edi, [r13 + HC_FD]
    test    edi, edi
    js      .cc_done

    mov     edi, [rbx + HSRV_EPOLL_FD]
    mov     esi, HTTP_EPOLL_CTL_DEL
    mov     edx, [r13 + HC_FD]
    xor     r10d, r10d
    mov     eax, SYS_epoll_ctl
    syscall

    mov     edi, [r13 + HC_FD]
    push    byte SYS_close
    pop     rax
    syscall

    mov     rdi, r13
    call    _http_conn_free_req_dyn

    lea     rdi, [r13 + HC_TX_DYN_PTR]
    call    _http_munmap_pair
    mov     rax, [r13 + HC_TX_FAST]
    mov     [r13 + HC_TX_PTR], rax
    mov     qword [r13 + HC_TX_CAP], HTTP_TX_FAST_SZ
    cld
    xor     eax, eax
    lea     rdi, [r13 + HC_TX_LEN]
    mov     ecx, 4
    rep     stosq
    mov     dword [r13 + HC_FD], -1
    mov     [r13 + HC_STATE], eax
    mov     [r13 + HC_EPOLL_OUT], eax
    mov     [r13 + HC_HDR_LEN], rax
    inc     dword [r13 + HC_GEN]
    dec     dword [rbx + HSRV_ACTIVE_CONNS]
.cc_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

_http_conn_set_epoll:
    mov     [rsi + HC_EPOLL_OUT], ecx
    mov     r8d, edx
    mov     edx, [rsi + HC_FD]
    xor     eax, eax
    test    ecx, 2
    jnz     .ce_o
    mov     eax, HTTP_EPOLLIN | HTTP_EPOLLRDHUP
.ce_o:
    test    ecx, 1
    jz      .ce_m
    or      eax, HTTP_EPOLLOUT
.ce_m:
    mov     ecx, eax
    mov     edi, [rdi + HSRV_EPOLL_FD]
    mov     esi, HTTP_EPOLL_CTL_MOD
    jmp     _http_epoll_ctl

; INTERNAL: _http_conn_flush_tx(srv [rdi], conn [rsi], conn_idx [edx]) -> eax (0 ok, 1 closed)
_http_conn_flush_tx:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx

.ft_lp:
    mov     rdx, [r12 + HC_TX_LEN]
    sub     rdx, [r12 + HC_TX_SENT]
    jz      .ft_drained
    mov     edi, [r12 + HC_FD]
    mov     rsi, [r12 + HC_TX_PTR]
    add     rsi, [r12 + HC_TX_SENT]
    mov     r10d, HTTP_MSG_NOSIGNAL
    xor     r8d, r8d
    xor     r9d, r9d
    push    byte SYS_sendto
    pop     rax
    syscall
    cmp     rax, 0
    jg      .ft_adv
    cmp     rax, -HTTP_EINTR
    je      .ft_lp
    cmp     rax, -HTTP_EAGAIN
    je      .ft_eagain
    mov     rdi, rbx
    mov     esi, r13d
    call    _http_conn_close
    mov     eax, 1
    jmp     .ft_ret

.ft_adv:
    add     [r12 + HC_TX_SENT], rax
    jmp     .ft_lp

.ft_eagain:
    mov     ecx, [r12 + HC_EPOLL_OUT]
    test    ecx, 1
    jnz     .ft_ok
    or      ecx, 1
    call    .ft_sep
    jmp     .ft_ok

.ft_drained:
    xor     eax, eax
    mov     [r12 + HC_TX_LEN], rax
    mov     [r12 + HC_TX_SENT], rax
    mov     ecx, [r12 + HC_EPOLL_OUT]
    test    ecx, 1
    jz      .ft_chk_resp
    and     ecx, ~1
    call    .ft_sep

.ft_chk_resp:
    cmp     dword [r12 + HC_STATE], HCONN_WRITE_RESP
    jne     .ft_ok
    cmp     dword [r12 + HC_KEEP_ALIVE], 0
    je      .ft_close_done

    mov     rdi, r12
    call    _http_conn_free_req_dyn
    inc     dword [r12 + HC_REQ_COUNT]
    mov     dword [r12 + HC_STATE], HCONN_READ_HDR
    test    dword [r12 + HC_EPOLL_OUT], 2
    jz      .ft_ka_ts
    xor     ecx, ecx
    call    .ft_sep
.ft_ka_ts:
    call    _http_now_ns
    mov     [r12 + HC_HDR_START_NS], rax
    cmp     dword [r12 + HC_HDR_LEN], 0
    je      .ft_ok
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    _http_try_parse_hdr
    jmp     .ft_ok
.ft_sep:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    jmp     _http_conn_set_epoll

.ft_close_done:
    mov     rdi, rbx
    mov     esi, r13d
    call    _http_conn_close
    mov     eax, 1
    jmp     .ft_ret

.ft_ok:
    xor     eax, eax
.ft_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_send_err_id(srv [rdi], conn [rsi], conn_idx [edx], err_sid [ecx])
_http_send_err_id:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    cmp     ecx, SID_ERR_413
    ja      .sei_c408
    inc     qword [rbx + HSRV_TOTAL_BAD_REQS]
    jmp     .sei_go
.sei_c408:
    cmp     ecx, SID_ERR_408
    jne     .sei_go
    inc     qword [rbx + HSRV_TOTAL_TIMEOUTS]
.sei_go:
    xor     eax, eax
    mov     [r12 + HC_KEEP_ALIVE], eax
    mov     [r12 + HC_TX_LEN], rax
    mov     [r12 + HC_TX_SENT], rax
    mov     dword [r12 + HC_STATE], HCONN_WRITE_RESP
    mov     rdi, r12
    mov     esi, ecx
    call    _http_tx_s
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    _http_conn_flush_tx
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 3. Zero-Copy RFC 8259 JSON Parser, Unescaper & Qwen3 ChatML Formatter
; ============================================================================

_jp_skip_ws:
    mov     rax, rdi
.jws_lp:
    cmp     rax, rsi
    jae     .jws_done
    movzx   ecx, byte [rax]
    cmp     cl, ' '
    je      .jws_adv
    cmp     cl, 9
    je      .jws_adv
    cmp     cl, 10
    je      .jws_adv
    cmp     cl, 13
    je      .jws_adv
    ret
.jws_adv:
    inc     rax
    jmp     .jws_lp
.jws_done:
    ret

_jp_hex4:
    lea     rax, [rdi + 4]
    cmp     rax, rsi
    ja      .jh_bad
    xor     eax, eax
    xor     ecx, ecx
.jh_lp:
    shl     eax, 4
    movzx   edx, byte [rdi + rcx]
    lea     r8d, [edx - '0']
    cmp     r8d, 10
    jb      .jh_add
    or      edx, 32
    lea     r8d, [edx - 'a']
    cmp     r8d, 6
    jae     .jh_bad
    add     r8d, 10
.jh_add:
    or      eax, r8d
    inc     ecx
    cmp     ecx, 4
    jb      .jh_lp
    ret
.jh_bad:
    mov     eax, -1
    ret

_jp_emit_utf8_cp:
    cmp     edx, 0x80
    jae     .eu_m
    test    rdi, rdi
    jz      .eu_i1
    cmp     r8, rsi
    jae     .eu_done
    mov     [rdi + r8], dl
.eu_i1:
    inc     r8
    ret
.eu_m:
    ; Compact unified 2/3/4-byte UTF-8 encoder into 4B stack buf (bit-exact U+0080..U+10FFFF)
    sub     rsp, 8
    mov     ecx, 2
    mov     r11b, 0xC0
    cmp     edx, 0x800
    jb      .eu_enc
    mov     ecx, 3
    mov     r11b, 0xE0
    cmp     edx, 0x10000
    jb      .eu_enc
    mov     ecx, 4
    mov     r11b, 0xF0
.eu_enc:
    lea     r9d, [ecx - 1]
.eu_elp:
    mov     eax, edx
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rsp + r9], al
    shr     edx, 6
    dec     r9d
    jnz     .eu_elp
    or      dl, r11b
    mov     [rsp], dl
.eu_copy:
    test    rdi, rdi
    jz      .eu_adv
    lea     rax, [r8 + rcx]
    cmp     rax, rsi
    ja      .eu_pop
    lea     r11, [rdi + r8]
    xor     edx, edx
.eu_clp:
    mov     al, [rsp + rdx]
    mov     [r11 + rdx], al
    inc     edx
    cmp     edx, ecx
    jb      .eu_clp
.eu_adv:
    add     r8, rcx
.eu_pop:
    add     rsp, 8
.eu_done:
    ret

; INTERNAL: _jp_unescape_str(p [rdi], end [rsi], dst [rdx], dst_cap [rcx], out_written [r8]) -> rax
_jp_unescape_str:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    mov     r13, rcx
    mov     r14, r8
    xor     r15d, r15d
    cmp     rbx, rbp
    jae     .jus_bad
    cmp     byte [rbx], '"'
    jne     .jus_bad
    inc     rbx
    xor     r9d, r9d
    lea     r10, [rel http_utf8d]

.jus_lp:
    cmp     rbx, rbp
    jae     .jus_bad
    movzx   eax, byte [rbx]
    cmp     al, '"'
    je      .jus_close
    cmp     al, '\'
    je      .jus_esc
    cmp     al, 0x20
    jb      .jus_bad
    movzx   edx, byte [r10 + rax]
    add     r9d, edx
    movzx   r9d, byte [r10 + 256 + r9]
    cmp     r9d, 12
    je      .jus_bad
    inc     rbx
.jus_emit1:
    test    r12, r12
    jz      .jus_radv
    cmp     r15, r13
    jae     .jus_lp
    mov     [r12 + r15], al
.jus_radv:
    inc     r15
    jmp     .jus_lp

.jus_esc:
    test    r9d, r9d
    jnz     .jus_bad
    inc     rbx
    cmp     rbx, rbp
    jae     .jus_bad
    movzx   eax, byte [rbx]
    inc     rbx
    cmp     al, 'u'
    je      .jus_eu
    lea     rdx, [rel .jus_etbl]
    xor     ecx, ecx
.jus_elp:
    cmp     al, [rdx + rcx*2]
    je      .jus_efnd
    inc     ecx
    cmp     ecx, 8
    jb      .jus_elp
    jmp     .jus_bad
.jus_efnd:
    mov     al, [rdx + rcx*2 + 1]
    jmp     .jus_emit1
section .rodata
.jus_etbl:
    db '"', '"', '\', '\', '/', '/', 'b', 8, 'f', 12, 'n', 10, 'r', 13, 't', 9
section .text

.jus_eu:
    mov     rdi, rbx
    mov     rsi, rbp
    call    _jp_hex4
    test    eax, eax
    js      .jus_bad
    add     rbx, 4
    mov     edx, eax
    cmp     edx, 0xD800
    jb      .jus_ecp
    cmp     edx, 0xDFFF
    ja      .jus_ecp
    cmp     edx, 0xDC00
    jae     .jus_bad
    lea     rax, [rbx + 6]
    cmp     rax, rbp
    ja      .jus_bad
    cmp     word [rbx], 0x755C          ; "\u"
    jne     .jus_bad
    push    rdx
    lea     rdi, [rbx + 2]
    mov     rsi, rbp
    call    _jp_hex4
    pop     rdx
    test    eax, eax
    js      .jus_bad
    cmp     eax, 0xDC00
    jb      .jus_bad
    cmp     eax, 0xDFFF
    ja      .jus_bad
    add     rbx, 6
    sub     edx, 0xD800
    shl     edx, 10
    sub     eax, 0xDC00
    add     edx, eax
    add     edx, 0x10000
.jus_ecp:
    mov     rdi, r12
    mov     rsi, r13
    mov     r8, r15
    call    _jp_emit_utf8_cp
    mov     r15, r8
    xor     r9d, r9d
    lea     r10, [rel http_utf8d]
    jmp     .jus_lp

.jus_close:
    test    r9d, r9d
    jnz     .jus_bad
    inc     rbx
    test    r14, r14
    jz      .jus_ok
    mov     [r14], r15
.jus_ok:
    mov     rax, rbx
    jmp     .jus_ret
.jus_bad:
    xor     eax, eax
.jus_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

_jp_skip_number:
    mov     rax, rdi
    cmp     rax, rsi
    jae     .jsn_bad
    cmp     byte [rax], '-'
    jne     .jsn_int
    inc     rax
    cmp     rax, rsi
    jae     .jsn_bad
.jsn_int:
    movzx   ecx, byte [rax]
    cmp     cl, '0'
    je      .jsn_z
    sub     ecx, '1'
    cmp     ecx, 9
    jae     .jsn_bad
    call    .jsn_digs
    jmp     .jsn_frac
.jsn_z:
    inc     rax
.jsn_frac:
    cmp     rax, rsi
    jae     .jsn_ok
    cmp     byte [rax], '.'
    jne     .jsn_exp
    inc     rax
    call    .jsn_dig1
    jc      .jsn_bad
.jsn_exp:
    cmp     rax, rsi
    jae     .jsn_ok
    movzx   ecx, byte [rax]
    or      cl, 32
    cmp     cl, 'e'
    jne     .jsn_ok
    inc     rax
    cmp     rax, rsi
    jae     .jsn_bad
    movzx   ecx, byte [rax]
    cmp     cl, '+'
    je      .jsn_es
    cmp     cl, '-'
    jne     .jsn_ed
.jsn_es:
    inc     rax
.jsn_ed:
    call    .jsn_dig1
    jc      .jsn_bad
.jsn_ok:
    ret
.jsn_bad:
    xor     eax, eax
    ret
.jsn_dig1:
    cmp     rax, rsi
    jae     .jsn_dc
    movzx   ecx, byte [rax]
    sub     ecx, '0'
    cmp     ecx, 10
    jae     .jsn_dc
.jsn_digs:
    inc     rax
    cmp     rax, rsi
    jae     .jsn_dok
    movzx   ecx, byte [rax]
    sub     ecx, '0'
    cmp     ecx, 10
    jb      .jsn_digs
.jsn_dok:
    clc
    ret
.jsn_dc:
    stc
    ret

_jp_skip_val:
    push    rbx
    push    rbp
    push    r12
    mov     rbp, rsi
    mov     r12d, edx
    call    _jp_skip_ws
    mov     rbx, rax
    cmp     rbx, rbp
    jae     .jsv_bad
    movzx   eax, byte [rbx]
    cmp     al, '"'
    je      .jsv_str
    cmp     al, '{'
    je      .jsv_obj
    cmp     al, '['
    je      .jsv_arr
    cmp     al, 't'
    je      .jsv_true
    cmp     al, 'f'
    je      .jsv_false
    cmp     al, 'n'
    je      .jsv_null
    mov     rdi, rbx
    mov     rsi, rbp
    call    _jp_skip_number
    jmp     .jsv_ret
.jsv_str:
    mov     rdi, rbx
    mov     rsi, rbp
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    _jp_unescape_str
    jmp     .jsv_ret
.jsv_true:
    mov     edx, 0x65757274
.jsv_lit4:
    lea     rax, [rbx + 4]
    cmp     rax, rbp
    ja      .jsv_bad
    cmp     [rbx], edx
    jne     .jsv_bad
    jmp     .jsv_ret
.jsv_null:
    mov     edx, 0x6c6c756e
    jmp     .jsv_lit4
.jsv_false:
    lea     rax, [rbx + 5]
    cmp     rax, rbp
    ja      .jsv_bad
    cmp     dword [rbx], 0x736c6166
    jne     .jsv_bad
    cmp     byte [rbx + 4], 'e'
    jne     .jsv_bad
    jmp     .jsv_ret
.jsv_obj:
    mov     ecx, '}'
    jmp     .jsv_cont
.jsv_arr:
    mov     ecx, ']'
.jsv_cont:
    cmp     r12d, HTTP_JSON_MAX_DEPTH
    jae     .jsv_bad
    push    rcx                         ; [rsp] = close char ('}' or ']')
    lea     rdi, [rbx + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rbx, rax
    cmp     rbx, rbp
    jae     .jsv_cbad
    mov     al, [rsp]
    cmp     byte [rbx], al
    je      .jsv_cinc
.jsv_clp:
    cmp     byte [rsp], '}'
    jne     .jsv_cval
    mov     rdi, rbx
    mov     rsi, rbp
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    _jp_unescape_str
    test    rax, rax
    jz      .jsv_cbad
    mov     rdi, rax
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rbx, rax
    cmp     rbx, rbp
    jae     .jsv_cbad
    cmp     byte [rbx], ':'
    jne     .jsv_cbad
    inc     rbx
.jsv_cval:
    mov     rdi, rbx
    mov     rsi, rbp
    lea     edx, [r12d + 1]
    call    _jp_skip_val
    test    rax, rax
    jz      .jsv_cbad
    mov     rdi, rax
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rbx, rax
    cmp     rbx, rbp
    jae     .jsv_cbad
    mov     rdi, rbx
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .jsv_cend
    mov     rbx, rax
    jmp     .jsv_clp
.jsv_cend:
    mov     al, [rsp]
    cmp     byte [rbx], al
    jne     .jsv_cbad
.jsv_cinc:
    pop     rcx
    lea     rax, [rbx + 1]
    jmp     .jsv_ret
.jsv_cbad:
    pop     rcx
.jsv_bad:
    xor     eax, eax
.jsv_ret:
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _jp_step_comma(p [rdi], end [rsi]) -> rax (ptr after ','+ws, or 0 if not ',')
_jp_step_comma:
    cmp     rdi, rsi
    jae     .jsc_no
    cmp     byte [rdi], ','
    jne     .jsc_no
    inc     rdi
    jmp     _jp_skip_ws
.jsc_no:
    xor     eax, eax
    ret

; INTERNAL: _jp_next_kv(p [rdi], end [rsi], kv_buf [rdx: {key[32], klen@32, val_s@40, val_e@48}])
;   -> rax = ptr after value (skipped ws; points to ',' or '}'), or 0 on bad JSON!
_jp_next_kv:
    push    rbp
    push    r12
    mov     rbp, rsi                    ; end
    mov     r12, rdx                    ; kv_buf
    lea     r8, [r12 + 32]              ; klen_out
    mov     ecx, 32                     ; key_buf cap
    call    _jp_unescape_str
    test    rax, rax
    jz      .nkv_bad
    mov     rdi, rax
    mov     rsi, rbp
    call    _jp_skip_ws
    cmp     rax, rbp
    jae     .nkv_bad
    cmp     byte [rax], ':'
    jne     .nkv_bad
    lea     rdi, [rax + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     [r12 + 40], rax             ; val_s
    mov     rdi, rax
    mov     rsi, rbp
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .nkv_bad
    mov     [r12 + 48], rax             ; val_e
    mov     rdi, rax
    mov     rsi, rbp
    call    _jp_skip_ws
    jmp     .nkv_ret
.nkv_bad:
    xor     eax, eax
.nkv_ret:
    pop     r12
    pop     rbp
    ret

; INTERNAL: _jp_obj_find_key(obj_s [rdi], end [rsi], key_cstr [rdx],
;                            out_vs [rcx], out_ve [r8]) -> rax (ptr after '}', or 0 on bad JSON)
; Validates `{ ... }`; sets *out_vs = 0 if not found, else val_start (and *out_ve if r8 != 0).
_jp_obj_find_key:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64                     ; [0..55]=kv_buf
    and     qword [rcx], 0
    mov     rbx, rdi
    mov     rbp, rsi
    mov     esi, edx
    call    _http_str_ptr
    mov     r12, rsi
    mov     r13, rcx
    mov     r14, r8
    cmp     rbx, rbp
    jae     .ofk_bad
    cmp     byte [rbx], '{'
    jne     .ofk_bad
    lea     rdi, [rbx + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rbx, rax
    cmp     rbx, rbp
    jae     .ofk_bad
    cmp     byte [rbx], '}'
    je      .ofk_ok
.ofk_lp:
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, rsp
    call    _jp_next_kv
    test    rax, rax
    jz      .ofk_bad
    mov     rbx, rax
    mov     rdi, rsp
    mov     rsi, [rsp + 32]
    mov     rdx, r12
    call    _http_streq_cstr
    test    eax, eax
    jz      .ofk_nx
    mov     rax, [rsp + 40]
    mov     [r13], rax
    test    r14, r14
    jz      .ofk_nx
    mov     rax, [rsp + 48]
    mov     [r14], rax
.ofk_nx:
    mov     rdi, rbx
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .ofk_end
    mov     rbx, rax
    jmp     .ofk_lp
.ofk_end:
    cmp     rbx, rbp
    jae     .ofk_bad
    cmp     byte [rbx], '}'
    jne     .ofk_bad
.ofk_ok:
    lea     rax, [rbx + 1]
    jmp     .ofk_ret
.ofk_bad:
    xor     eax, eax
.ofk_ret:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

_jp_parse_i64:
    xor     r8d, r8d
    cmp     rdi, rsi
    jae     .pi6_bad
    cmp     byte [rdi], '-'
    jne     .pi6_d0
    mov     r8d, 1
    inc     rdi
    cmp     rdi, rsi
    jae     .pi6_bad
.pi6_d0:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 10
    jae     .pi6_bad
    xor     eax, eax
    mov     r9, 0x0CCCCCCCCCCCCCCC
.pi6_lp:
    cmp     rdi, rsi
    jae     .pi6_fin
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 10
    jae     .pi6_bad
    cmp     rax, r9
    ja      .pi6_bad
    imul    rax, rax, 10
    add     rax, rcx
    jc      .pi6_bad
    inc     rdi
    jmp     .pi6_lp
.pi6_fin:
    mov     r9, 0x7FFFFFFFFFFFFFFF
    add     r9, r8
    cmp     rax, r9
    ja      .pi6_bad
    test    r8d, r8d
    jz      .pi6_st
    neg     rax
.pi6_st:
    mov     [rdx], rax
    mov     eax, 1
    ret
.pi6_bad:
    xor     eax, eax
    ret

_jp_parse_f32:
    xor     r8d, r8d
    xorpd   xmm0, xmm0
    movsd   xmm2, [rel http_f64_ten]
    cmp     rdi, rsi
    jae     .pf_bad
    cmp     byte [rdi], '-'
    jne     .pf_int
    mov     r8d, 1
    inc     rdi
    cmp     rdi, rsi
    jae     .pf_bad
.pf_int:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 10
    jae     .pf_bad
.pf_ilp:
    mulsd   xmm0, xmm2
    cvtsi2sd xmm1, ecx
    addsd   xmm0, xmm1
    inc     rdi
    cmp     rdi, rsi
    jae     .pf_fin
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 10
    jb      .pf_ilp
    cmp     byte [rdi], '.'
    jne     .pf_exp
    inc     rdi
    movsd   xmm3, xmm2
.pf_flp:
    cmp     rdi, rsi
    jae     .pf_fin
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 10
    jae     .pf_exp
    cvtsi2sd xmm1, ecx
    divsd   xmm1, xmm3
    addsd   xmm0, xmm1
    mulsd   xmm3, xmm2
    inc     rdi
    jmp     .pf_flp
.pf_exp:
    cmp     rdi, rsi
    jae     .pf_fin
    movzx   ecx, byte [rdi]
    or      cl, 32
    cmp     cl, 'e'
    jne     .pf_fin
    inc     rdi
    xor     r9d, r9d
    cmp     rdi, rsi
    jae     .pf_fin
    cmp     byte [rdi], '-'
    jne     .pf_ep
    mov     r9d, 1
    inc     rdi
    jmp     .pf_ed
.pf_ep:
    cmp     byte [rdi], '+'
    jne     .pf_ed
    inc     rdi
.pf_ed:
    xor     r10d, r10d
.pf_edlp:
    cmp     rdi, rsi
    jae     .pf_ea
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 10
    jae     .pf_ea
    imul    r10d, r10d, 10
    add     r10d, ecx
    cmp     r10d, 308
    jbe     .pf_ec
    mov     r10d, 308
.pf_ec:
    inc     rdi
    jmp     .pf_edlp
.pf_ea:
    test    r10d, r10d
    jz      .pf_fin
.pf_ealp:
    test    r9d, r9d
    jnz     .pf_ediv
    mulsd   xmm0, xmm2
    jmp     .pf_enx
.pf_ediv:
    divsd   xmm0, xmm2
.pf_enx:
    dec     r10d
    jnz     .pf_ealp
.pf_fin:
    cvtsd2ss xmm0, xmm0
    movd    eax, xmm0
    mov     ecx, eax
    and     ecx, 0x7F800000
    cmp     ecx, 0x7F800000
    je      .pf_bad
    test    r8d, r8d
    jz      .pf_st
    xor     eax, 0x80000000
.pf_st:
    mov     [rdx], eax
    mov     eax, 1
    ret
.pf_bad:
    xor     eax, eax
    ret

; INTERNAL: _http_prompt_ensure(conn [rdi], add_len [rsi]) -> eax (0 ok, -1 oom); preserves rdi=conn
_http_prompt_ensure:
    mov     rax, [rdi + HC_PROMPT_LEN]
    add     rax, rsi
    jc      .pe_fail
    cmp     rax, [rdi + HC_PROMPT_CAP]
    jbe     .pe_ok
    cmp     rax, 33554432
    ja      .pe_fail
    mov     rcx, [rdi + HC_PROMPT_CAP]
.pe_glp:
    shl     rcx, 1
    cmp     rcx, rax
    jb      .pe_glp
    push    rdi
    mov     rdx, [rdi + HC_PROMPT_LEN]
    lea     rdi, [rdi + HC_PROMPT_PTR]
    mov     rsi, rcx
    call    _http_buf_grow
    pop     rdi
    ret
.pe_ok:
    xor     eax, eax
    ret
.pe_fail:
    mov     eax, -1
    ret

; INTERNAL: _http_prompt_append(conn [rdi], src [rsi], len [rdx]) -> preserves rdi=conn!
_http_prompt_append:
    push    rdi
    push    rsi
    push    rdx
    mov     rsi, rdx
    call    _http_prompt_ensure
    pop     rdx
    pop     rsi
    pop     rdi
    test    eax, eax
    js      .pa_ret
    push    rdi
    add     rdi, HC_PROMPT_PTR
    call    _http_bw_app
    pop     rdi
.pa_ret:
    ret

; INTERNAL: _http_pr_s(conn [rdi], sid [esi]) -> preserves rdi=conn!
_http_pr_s:
    call    _http_str_ptr
    push    rdi
    push    rsi
    mov     rdi, rsi
    call    _http_strlen
    mov     rdx, rax
    pop     rsi
    pop     rdi
    jmp     _http_prompt_append

; INTERNAL: _http_prompt_append_json_str(conn [rdi], p_quote [rsi], end [rdx])
_http_prompt_append_json_str:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     rcx, [rbx + HC_PROMPT_CAP]
    sub     rcx, [rbx + HC_PROMPT_LEN]
    mov     rax, r13
    sub     rax, r12
    cmp     rax, rcx
    jbe     .pjs_go
    mov     rdi, r12
    mov     rsi, r13
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, rsp
    call    _jp_unescape_str
    test    rax, rax
    jz      .pjs_done
    mov     rdi, rbx
    mov     rsi, [rsp]
    call    _http_prompt_ensure
    test    eax, eax
    js      .pjs_done
.pjs_go:
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, [rbx + HC_PROMPT_PTR]
    add     rdx, [rbx + HC_PROMPT_LEN]
    mov     rcx, [rbx + HC_PROMPT_CAP]
    sub     rcx, [rbx + HC_PROMPT_LEN]
    mov     r8, rsp
    call    _jp_unescape_str
    test    rax, rax
    jz      .pjs_done
    mov     rcx, [rsp]
    add     [rbx + HC_PROMPT_LEN], rcx
.pjs_done:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_append_content_val(conn [rdi], val_p [rsi], end [rdx]) -> eax (1 ok, 0 bad)
_http_append_content_val:
    push    rbx
    push    rbp
    push    r12
    sub     rsp, 16
    mov     rbx, rdi
    mov     r12, rsi
    mov     rbp, rdx
    cmp     r12, rbp
    jae     .acv_bad
    movzx   eax, byte [r12]
    cmp     al, '"'
    je      .acv_str
    cmp     al, 'n'
    je      .acv_ok
    cmp     al, '['
    jne     .acv_bad
    lea     rdi, [r12 + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
    cmp     r12, rbp
    jae     .acv_bad
    cmp     byte [r12], ']'
    je      .acv_ok
.acv_alp:
    cmp     r12, rbp
    jae     .acv_bad
    cmp     byte [r12], '{'
    jne     .acv_sk
    mov     [rsp + 8], r12
    mov     rdi, r12
    mov     rsi, rbp
    push    byte SID_K_TEXT
    pop     rdx
    mov     rcx, rsp
    xor     r8d, r8d
    call    _jp_obj_find_key
    test    rax, rax
    jz      .acv_bad
    mov     r12, rax
    mov     rsi, [rsp]
    test    rsi, rsi
    jz      .acv_chk_img
    cmp     byte [rsi], '"'
    jne     .acv_anx
    mov     rdi, rbx
    mov     rdx, rbp
    call    _http_prompt_append_json_str
    jmp     .acv_anx
.acv_chk_img:
    mov     rdi, [rsp + 8]
    mov     rsi, rbp
    push    byte SID_K_IMAGE_URL
    pop     rdx
    mov     rcx, rsp
    xor     r8d, r8d
    call    _jp_obj_find_key
    test    rax, rax
    jz      .acv_anx
    cmp     qword [rsp], 0
    je      .acv_anx
    mov     rdi, rbx
    push    byte SID_IMG_TAG
    pop     rsi
    call    _http_pr_s
    jmp     .acv_anx
.acv_sk:
    mov     rdi, r12
    mov     rsi, rbp
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .acv_bad
    mov     r12, rax
.acv_anx:
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .acv_adn
    mov     r12, rax
    jmp     .acv_alp
.acv_adn:
    cmp     r12, rbp
    jae     .acv_bad
    cmp     byte [r12], ']'
    jne     .acv_bad
    jmp     .acv_ok
.acv_str:
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, rbp
    call    _http_prompt_append_json_str
.acv_ok:
    mov     eax, 1
    jmp     .acv_ret
.acv_bad:
    xor     eax, eax
.acv_ret:
    add     rsp, 16
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _http_prompt_append_tools(conn [rdi], tools_ptr [rsi], tools_len [edx])
_http_prompt_append_tools:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    push    byte SID_TOOLS_HDR
    pop     rsi
    call    _http_pr_s
    mov     rsi, r12
    mov     edx, r13d
    call    _http_prompt_append
    push    byte SID_TOOLS_FTR
    pop     rsi
    call    _http_pr_s
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_format_chat_messages(conn [rdi], msgs_arr [rsi], end [rdx],
;                                      tools_ptr [rcx], tools_len [r8d]) -> eax (1 ok, 0 bad)
_http_append_asst_tcs:
    push    rbx
    push    rbp
    push    r12
    sub     rsp, 48                     ; [0]=fs, [8]=fe, [16]=ns, [24]=ne, [32]=as, [40]=ae
    mov     rbx, rdi
    mov     r12, rsi
    mov     rbp, rdx
    cmp     r12, rbp
    jae     .atc_ret
    cmp     byte [r12], '['
    jne     .atc_ret
    lea     rdi, [r12 + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
.atc_alp:
    mov     rdi, r12
    mov     rsi, rbp
    push    byte SID_K_FUNCTION
    pop     rdx
    mov     rcx, rsp
    lea     r8, [rsp + 8]
    call    _jp_obj_find_key
    test    rax, rax
    jz      .atc_ret
    mov     r12, rax
    mov     rdi, [rsp]
    test    rdi, rdi
    jz      .atc_anx
    mov     rsi, [rsp + 8]
    push    byte SID_K_NAME
    pop     rdx
    lea     rcx, [rsp + 16]
    lea     r8, [rsp + 24]
    call    _jp_obj_find_key
    test    rax, rax
    jz      .atc_anx
    cmp     qword [rsp + 16], 0
    je      .atc_anx
    mov     rdi, [rsp]
    mov     rsi, [rsp + 8]
    push    byte SID_K_ARGUMENTS
    pop     rdx
    lea     rcx, [rsp + 32]
    lea     r8, [rsp + 40]
    call    _jp_obj_find_key
    mov     rdi, rbx
    push    byte SID_TCALL_OPEN
    pop     rsi
    call    _http_pr_s
    mov     rsi, [rsp + 16]
    mov     rdx, [rsp + 24]
    sub     rdx, rsi
    call    _http_prompt_append
    push    byte SID_TCALL_MID
    pop     rsi
    call    _http_pr_s
    mov     rsi, [rsp + 32]
    test    rsi, rsi
    jz      .atc_ae
    cmp     byte [rsi], '"'
    jne     .atc_ar
    mov     rdx, rbp
    call    _http_prompt_append_json_str
    jmp     .atc_ac
.atc_ar:
    mov     rdx, [rsp + 40]
    sub     rdx, rsi
    call    _http_prompt_append
    jmp     .atc_ac
.atc_ae:
    push    byte SID_EMPTY_OBJ
    pop     rsi
    call    _http_pr_s
.atc_ac:
    mov     rdi, rbx
    push    byte SID_TCALL_CLOSE
    pop     rsi
    call    _http_pr_s
.atc_anx:
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rdi, rax
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .atc_ret
    mov     r12, rax
    jmp     .atc_alp
.atc_ret:
    add     rsp, 48
    pop     r12
    pop     rbp
    pop     rbx
    ret

_http_format_chat_messages:
    push    rbx
    push    rbp
    push    r12
    sub     rsp, 96
    mov     rbx, rdi
    mov     r12, rsi
    mov     rbp, rdx
    mov     [rsp + 56], rcx
    mov     [rsp + 64], r8d
    and     dword [rsp + 68], 0

    cmp     r12, rbp
    jae     .fcm_bad
    cmp     byte [r12], '['
    jne     .fcm_bad
    lea     rdi, [r12 + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
    cmp     r12, rbp
    jae     .fcm_bad
    cmp     byte [r12], ']'
    je      .fcm_bad

.fcm_mlp:
    cmp     r12, rbp
    jae     .fcm_bad
    cmp     byte [r12], '{'
    jne     .fcm_bad
    xor     eax, eax
    mov     [rsp + 72], eax
    mov     [rsp + 80], rax
    mov     [rsp + 88], rax
    lea     rdi, [r12 + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
    cmp     r12, rbp
    jae     .fcm_bad
    cmp     byte [r12], '}'
    je      .fcm_bad

.fcm_klp:
    mov     rdi, r12
    mov     rsi, rbp
    mov     rdx, rsp
    call    _jp_next_kv
    test    rax, rax
    jz      .fcm_bad
    mov     r12, rax

    mov     rdi, rsp
    mov     rsi, [rsp + 32]
    push    byte SID_T_MSG_KEYS
    pop     rdx
    call    _http_str_idx_ex
    test    eax, eax
    js      .fcm_knx
    jz      .fcm_role
    mov     rcx, [rsp + 40]
    mov     [rsp + 72 + rax*8], rcx     ; 1->[80]=content, 2->[88]=tool_calls!
    jmp     .fcm_knx

.fcm_role:
    mov     rdi, [rsp + 40]
    cmp     byte [rdi], '"'
    jne     .fcm_bad
    mov     rsi, rbp
    mov     rdx, rsp
    mov     ecx, 32
    lea     r8, [rsp + 32]
    call    _jp_unescape_str
    test    rax, rax
    jz      .fcm_bad
    mov     rdi, rsp
    mov     rsi, [rsp + 32]
    push    byte SID_T_ROLES
    pop     rdx
    call    _http_str_idx_ex
    mov     edx, 2
    test    eax, eax
    js      .fcm_rset
    lea     rcx, [rel .fcm_rmap]
    movzx   edx, byte [rcx + rax]
.fcm_rset:
    mov     [rsp + 72], edx
.fcm_knx:
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .fcm_emit
    mov     r12, rax
    jmp     .fcm_klp
section .rodata
.fcm_rmap:
    db 1, 1, 3, 4
section .text

.fcm_emit:
    cmp     r12, rbp
    jae     .fcm_bad
    cmp     byte [r12], '}'
    jne     .fcm_bad
    inc     r12
    mov     eax, [rsp + 72]
    test    eax, eax
    jz      .fcm_bad

    cmp     dword [rsp + 64], 0
    je      .fcm_hdr
    cmp     dword [rsp + 68], 0
    jne     .fcm_hdr
    cmp     eax, 1
    je      .fcm_hdr
    mov     dword [rsp + 68], 1
    mov     rdi, rbx
    push    byte SID_IM_SYS
    pop     rsi
    call    _http_pr_s
    mov     rsi, [rsp + 56]
    mov     edx, [rsp + 64]
    call    _http_prompt_append_tools
    mov     rdi, rbx
    push    byte SID_IM_END_NL
    pop     rsi
    call    _http_pr_s
    mov     eax, [rsp + 72]

.fcm_hdr:
    lea     rcx, [rel .fcm_hsid]
    movzx   esi, byte [rcx + rax - 1]
    mov     rdi, rbx
    call    _http_pr_s
    cmp     dword [rsp + 72], 4
    jne     .fcm_body
    push    byte SID_TRESP_OPEN
    pop     rsi
    call    _http_pr_s
section .rodata
.fcm_hsid:
    db SID_IM_SYS, SID_IM_USR, SID_IM_ASST, SID_IM_USR
section .text
.fcm_body:
    mov     rsi, [rsp + 80]
    test    rsi, rsi
    jz      .fcm_aft
    mov     rdi, rbx
    mov     rdx, rbp
    call    _http_append_content_val
    test    eax, eax
    jz      .fcm_bad
.fcm_aft:
    mov     eax, [rsp + 72]
    cmp     eax, 1
    jne     .fcm_tr3
    cmp     dword [rsp + 64], 0
    je      .fcm_end
    cmp     dword [rsp + 68], 0
    jne     .fcm_end
    mov     dword [rsp + 68], 1
    mov     rdi, rbx
    mov     rsi, [rsp + 56]
    mov     edx, [rsp + 64]
    call    _http_prompt_append_tools
    jmp     .fcm_end
.fcm_tr3:
    cmp     eax, 3
    jne     .fcm_tr4
    mov     rsi, [rsp + 88]
    test    rsi, rsi
    jz      .fcm_end
    mov     rdi, rbx
    mov     rdx, rbp
    call    _http_append_asst_tcs
    jmp     .fcm_end
.fcm_tr4:
    cmp     eax, 4
    jne     .fcm_end
    mov     rdi, rbx
    push    byte SID_TRESP_CLOSE
    pop     rsi
    call    _http_pr_s
.fcm_end:
    mov     rdi, rbx
    push    byte SID_IM_END_NL
    pop     rsi
    call    _http_pr_s
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rdi, rax
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .fcm_done
    mov     r12, rax
    jmp     .fcm_mlp
.fcm_done:
    cmp     rdi, rbp
    jae     .fcm_bad
    cmp     byte [rdi], ']'
    jne     .fcm_bad
    mov     rdi, rbx
    push    byte SID_IM_ASST
    pop     rsi
    call    _http_pr_s
    mov     eax, 1
    jmp     .fcm_ret
.fcm_bad:
    xor     eax, eax
.fcm_ret:
    add     rsp, 96
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _jp_parse_obj_bool(val_start [rdi], val_end [rsi], key_cstr [rdx]) -> eax (-2 bad, -1 unset, 0 false, 1 true)
_jp_parse_obj_bool:
    cmp     byte [rdi], 'n'
    je      .pob_un
    sub     rsp, 24
    mov     rcx, rsp
    xor     r8d, r8d
    call    _jp_obj_find_key
    test    rax, rax
    jz      .pob_bad
    mov     rcx, [rsp]
    add     rsp, 24
    test    rcx, rcx
    jz      .pob_un
    cmp     byte [rcx], 't'
    je      .pob_t
    cmp     byte [rcx], 'f'
    jne     .pob_un
    xor     eax, eax
    ret
.pob_t:
    mov     eax, 1
    ret
.pob_un:
    mov     eax, -1
    ret
.pob_bad:
    add     rsp, 24
    mov     eax, -2
    ret

; INTERNAL: _http_parse_openai_req(srv [rdi], conn [rsi], conn_idx [edx], out_req [rcx]) -> eax (1 ok, 0 bad)
_http_parse_openai_req:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104                    ; [0..31]=key, [32]=klen, [40]=vs, [48]=ve,
                                        ; [56]=srv, [64]=conn, [72]=msgs_p, [80]=prompt_p,
                                        ; [88]=has_max_comp, [92]=think_override (-1/0/1)
    mov     [rsp + 56], rdi
    mov     [rsp + 64], rsi
    mov     r15, rcx                    ; out_req
    xor     eax, eax
    mov     [rsp + 72], rax
    mov     [rsp + 80], rax
    mov     [rsp + 88], eax
    mov     dword [rsp + 92], -1

    mov     r13, rsi
    mov     r14d, edx
    cld
    mov     rdi, r15
    xor     eax, eax
    mov     ecx, HREQ_SIZE / 8
    rep     stosq

    mov     [r15 + HREQ_CONN_IDX], r14d
    mov     eax, [r13 + HC_GEN]
    mov     [r15 + HREQ_CONN_GEN], eax
    mov     eax, [r13 + HC_ENDPOINT]
    mov     [r15 + HREQ_ENDPOINT], eax
    mov     dword [r15 + HREQ_MAX_TOKENS], 4096
    mov     eax, [rel http_f32_def_temp]
    mov     [r15 + HREQ_TEMPERATURE], eax
    mov     eax, [rel http_f32_one]
    mov     [r15 + HREQ_TOP_P], eax
    mov     qword [r15 + HREQ_SEED], -1
    mov     rcx, [rsp + 56]
    mov     rax, [rcx + HSRV_MODEL_ID_PTR]
    mov     [r15 + HREQ_MODEL_PTR], rax
    mov     eax, [rcx + HSRV_MODEL_ID_LEN]
    mov     [r15 + HREQ_MODEL_LEN], eax

    mov     r12, [r13 + HC_BODY_PTR]
    mov     rax, [r13 + HC_BODY_LEN]
    lea     rbp, [r12 + rax]
    mov     [r15 + HREQ_RAW_BODY_PTR], r12
    mov     [r15 + HREQ_RAW_BODY_LEN], rax

    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
    cmp     r12, rbp
    jae     .por_bad
    cmp     byte [r12], '{'
    jne     .por_bad
    lea     rdi, [r12 + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
    cmp     r12, rbp
    jae     .por_bad
    cmp     byte [r12], '}'
    je      .por_bad

.por_lp:
    mov     rdi, r12
    mov     rsi, rbp
    mov     rdx, rsp
    call    _jp_next_kv
    test    rax, rax
    jz      .por_bad
    mov     r12, rax                    ; ptr at ',' or '}'
    mov     r13, [rsp + 40]             ; val_start
    mov     r14, [rsp + 48]             ; val_end

    ; Single table lookup + compact RIP-relative jump table for all 16 OpenAI keys!
    mov     rdi, rsp
    mov     rsi, [rsp + 32]
    push    byte SID_T_TOP_KEYS
    pop     rdx
    call    _http_str_idx_ex
    test    eax, eax
    js      .por_next
    lea     rdx, [rel .por_jt]
    movsxd  rcx, dword [rdx + rax*4]
    add     rcx, rdx
    jmp     rcx
section .rodata
align 4
.por_jt:
    dd .por_k_msgs - .por_jt, .por_k_prompt - .por_jt, .por_k_model - .por_jt, .por_k_stream - .por_jt
    dd .por_k_sopts - .por_jt, .por_k_maxtok - .por_jt, .por_k_maxcomp - .por_jt, .por_k_temp - .por_jt
    dd .por_k_topp - .por_jt, .por_k_topk - .por_jt, .por_k_seed - .por_jt, .por_k_stop - .por_jt
    dd .por_k_tools - .por_jt, .por_k_eth - .por_jt, .por_k_eth - .por_jt, .por_k_ctk - .por_jt
    dd .por_k_prespen - .por_jt
section .text
.por_k_eth:
    cmp     byte [r13], 'n'
    je      .por_next
    call    .por_pbool
    mov     [rsp + 92], eax
    jmp     .por_next
.por_k_ctk:
    mov     rdi, r13
    mov     rsi, r14
    push    byte SID_K_EN_THINK
    pop     rdx
    call    _jp_parse_obj_bool
    cmp     eax, -2
    je      .por_bad
    test    eax, eax
    js      .por_next
    mov     [rsp + 92], eax
    jmp     .por_next
.por_pbool:
    movzx   ecx, byte [r13]
    xor     eax, eax
    cmp     cl, 'f'
    je      .ppb_ok
    cmp     cl, 't'
    jne     .ppb_bad
    inc     eax
.ppb_ok:
    ret
.ppb_bad:
    pop     rcx
    jmp     .por_bad

.por_k_msgs:
    mov     [rsp + 72], r13
    jmp     .por_next
.por_k_prompt:
    mov     [rsp + 80], r13
    jmp     .por_next
.por_k_model:
    cmp     byte [r13], '"'
    jne     .por_bad
    mov     rbx, [rsp + 64]
    mov     rdi, r13
    mov     rsi, rbp
    lea     rdx, [rbx + HC_MODEL_BUF]
    mov     ecx, 31
    lea     r8, [rsp + 32]
    call    _jp_unescape_str
    test    rax, rax
    jz      .por_bad
    mov     eax, [rsp + 32]
    mov     [rbx + HC_MODEL_LEN], eax
    lea     rcx, [rbx + HC_MODEL_BUF]
    mov     [r15 + HREQ_MODEL_PTR], rcx
    mov     [r15 + HREQ_MODEL_LEN], eax
    jmp     .por_next
.por_k_stream:
    call    .por_pbool
    or      [r15 + HREQ_FLAGS], eax
    jmp     .por_next
.por_k_sopts:
    mov     rdi, r13
    mov     rsi, r14
    push    byte SID_K_INC_USAGE
    pop     rdx
    call    _jp_parse_obj_bool
    cmp     eax, -2
    je      .por_bad
    cmp     eax, 1
    jne     .por_next
    or      dword [r15 + HREQ_FLAGS], HTTP_REQF_INCLUDE_USAGE
    jmp     .por_next
.por_k_maxtok:
    cmp     dword [rsp + 88], 0
    jne     .por_next
.por_k_maxcomp:
.por_k_topk:
.por_k_seed:
    cmp     byte [r13], 'n'
    je      .por_next
    push    rax                         ; save key index (5, 6, 9, or 10)
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rsp + 40]             ; [rsp+32] before push
    call    _jp_parse_i64
    pop     rcx
    test    eax, eax
    jz      .por_bad
    mov     rax, [rsp + 32]
    cmp     ecx, 10
    je      .por_set_seed
    cmp     rax, 0x7FFFFFFF
    ja      .por_bad
    cmp     ecx, 9
    je      .por_set_topk
    mov     [r15 + HREQ_MAX_TOKENS], eax
    or      dword [r15 + HREQ_FLAGS], HTTP_REQF_HAS_MAX_TOKENS
    cmp     ecx, 6
    jne     .por_next
    mov     dword [rsp + 88], 1
    jmp     .por_next
.por_set_topk:
    mov     [r15 + HREQ_TOP_K], eax
    jmp     .por_next
.por_set_seed:
    mov     [r15 + HREQ_SEED], rax
    or      dword [r15 + HREQ_FLAGS], HTTP_REQF_HAS_SEED
    jmp     .por_next
.por_k_temp:
    lea     rdx, [r15 + HREQ_TEMPERATURE]
    mov     ecx, HTTP_REQF_HAS_TEMP
    jmp     .por_f32
.por_k_prespen:
    lea     rdx, [r15 + HREQ_PRESENCE_PENALTY]
    mov     ecx, HTTP_REQF_HAS_PRES_PEN
    jmp     .por_f32
.por_k_topp:
    lea     rdx, [r15 + HREQ_TOP_P]
    mov     ecx, HTTP_REQF_HAS_TOP_P
.por_f32:
    cmp     byte [r13], 'n'
    je      .por_next
    push    rcx
    mov     rdi, r13
    mov     rsi, r14
    call    _jp_parse_f32
    pop     rcx
    test    eax, eax
    jz      .por_bad
    or      [r15 + HREQ_FLAGS], ecx
    jmp     .por_next
.por_k_stop:
    cmp     byte [r13], 'n'
    je      .por_next
    cmp     byte [r13], '"'
    je      .por_stop1
    cmp     byte [r13], '['
    jne     .por_bad
    lea     rdi, [r13 + 1]
    mov     rsi, r14
    call    _jp_skip_ws
    mov     rbx, rax
.por_salp:
    cmp     rbx, r14
    jae     .por_bad
    cmp     byte [rbx], ']'
    je      .por_next
    cmp     byte [rbx], '"'
    jne     .por_bad
    mov     rdi, rbx
    call    .por_add_stop
    test    rax, rax
    jz      .por_bad
    mov     rdi, rax
    mov     rsi, r14
    call    _jp_skip_ws
    mov     rdi, rax
    mov     rsi, r14
    call    _jp_step_comma
    test    rax, rax
    jz      .por_next
    mov     rbx, rax
    jmp     .por_salp
.por_stop1:
    mov     rdi, r13
    call    .por_add_stop
    test    rax, rax
    jz      .por_bad
    jmp     .por_next

; Local helper: rdi=ptr at '"', r14=val_end, [rsp+72]=conn (caller pushed retaddr!)
.por_add_stop:
    mov     rcx, [rsp + 64 + 8]         ; conn
    mov     eax, [rcx + HC_N_STOP]
    cmp     eax, 4
    jae     .pas_skip
    mov     edx, eax
    shl     edx, 5
    lea     rdx, [rcx + HC_STOP_BUF + rdx]
    push    rdx
    push    rcx
    mov     rsi, r14
    mov     ecx, 31
    lea     r8, [rsp + 32 + 24]         ; &out_len
    call    _jp_unescape_str
    pop     rcx
    pop     rdx
    test    rax, rax
    jz      .pas_ret
    mov     r8d, [rsp + 32 + 8]         ; unescaped len
    test    r8d, r8d
    jz      .pas_ret
    mov     r9d, [rcx + HC_N_STOP]
    mov     [r15 + HREQ_STOP_PTRS + r9*8], rdx
    mov     [r15 + HREQ_STOP_LENS + r9*4], r8d
    mov     [rcx + HC_STOP_LENS + r9*4], r8d
    cmp     r8d, [rcx + HC_STOP_MAX_LEN]
    jbe     .pas_ml
    mov     [rcx + HC_STOP_MAX_LEN], r8d
.pas_ml:
    inc     r9d
    mov     [rcx + HC_N_STOP], r9d
    mov     [r15 + HREQ_N_STOP], r9d
    or      dword [r15 + HREQ_FLAGS], HTTP_REQF_HAS_STOP
    ret
.pas_skip:
    mov     rsi, r14
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    _jp_unescape_str
.pas_ret:
    ret
.por_k_tools:
    cmp     byte [r13], '['
    jne     .por_next
    mov     [r15 + HREQ_TOOLS_PTR], r13
    mov     rax, r14
    sub     rax, r13
    mov     [r15 + HREQ_TOOLS_LEN], eax
    or      dword [r15 + HREQ_FLAGS], HTTP_REQF_HAS_TOOLS

.por_next:
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .por_end
    mov     r12, rax
    jmp     .por_lp

.por_end:
    cmp     r12, rbp
    jae     .por_bad
    cmp     byte [r12], '}'
    jne     .por_bad
    lea     rdi, [r12 + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    cmp     rax, rbp
    jne     .por_bad

    mov     rbx, [rsp + 64]
    mov     rax, [rbx + HC_BODY_LEN]
    add     rax, 8192
    cmp     rax, HTTP_PROMPT_FAST_SZ
    jbe     .por_pbok
    lea     rdi, [rbx + HC_PROMPT_PTR]
    mov     rsi, rax
    xor     edx, edx
    call    _http_buf_grow
    test    eax, eax
    js      .por_bad
.por_pbok:
    and     qword [rbx + HC_PROMPT_LEN], 0

    cmp     dword [rbx + HC_ENDPOINT], HTTP_EP_CHAT
    jne     .por_ep_cmpl
    mov     rsi, [rsp + 72]
    test    rsi, rsi
    jz      .por_bad
    mov     rdi, rbx
    mov     rdx, rbp
    mov     rcx, [r15 + HREQ_TOOLS_PTR]
    mov     r8d, [r15 + HREQ_TOOLS_LEN]
    call    _http_format_chat_messages
    test    eax, eax
    jz      .por_bad
    jmp     .por_fin

.por_ep_cmpl:
    mov     rsi, [rsp + 80]
    test    rsi, rsi
    jz      .por_bad
    cmp     byte [rsi], '"'
    je      .por_cstr
    cmp     byte [rsi], '['
    jne     .por_bad
    lea     rdi, [rsi + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    cmp     byte [rax], '"'
    jne     .por_bad
    mov     rsi, rax
.por_cstr:
    mov     rdi, rbx
    mov     rdx, rbp
    call    _http_prompt_append_json_str

.por_fin:
    ; Addendum P0-2 (llama.cpp #31380, vllm #20662/#28330): Prefilled <think>\n support;
    ; explicit enable_thinking: false prefills empty closed <think>\n\n</think>\n\n
    ; (matching Qwen3.8 Jinja chat template and tokenizer_gguf.asm) in HDFA_CONTENT.
    mov     eax, [rsp + 92]             ; think_override (-1 unset, 0 off, 1 on)
    mov     r13, [rsp + 56]             ; srv
    cmp     dword [rbx + HC_ENDPOINT], HTTP_EP_CHAT
    sete    r14b                        ; r14b = is_chat
    test    eax, eax
    jz      .por_no_think
    cmp     eax, 1
    je      .por_want_think
    test    r14b, r14b
    jz      .por_chk_suf
    test    dword [r13 + HSRV_FLAGS], HTTP_CFG_PREFILL_THINK
    jz      .por_chk_suf
.por_want_think:
    test    r14b, r14b
    jz      .por_set_pf
    call    .por_ends_think
    test    eax, eax
    jnz     .por_set_pf
    mov     rdi, rbx
    push    byte SID_THINK_OPEN_NL
    pop     rsi
    call    _http_pr_s
    jmp     .por_set_pf
.por_no_think:
    test    r14b, r14b
    jz      .por_think_dn
    mov     rdi, rbx
    push    byte SID_THINK_EMPTY
    pop     rsi
    call    _http_pr_s
    jmp     .por_think_dn
.por_chk_suf:
    call    .por_ends_think
    test    eax, eax
    jz      .por_think_dn
.por_set_pf:
    or      dword [r15 + HREQ_FLAGS], HTTP_REQF_PREFILLED_THINK
    test    r14b, r14b
    jz      .por_think_dn
    test    dword [r13 + HSRV_FLAGS], HTTP_CFG_DISABLE_THINK_DFA
    jnz     .por_think_dn
    mov     dword [rbx + HC_THINK_STATE], HDFA_THINK
    jmp     .por_think_dn

.por_ends_think:
    mov     rsi, [rbx + HC_PROMPT_PTR]
    mov     rcx, [rbx + HC_PROMPT_LEN]
    test    rcx, rcx
    jz      .pet_no
    cmp     byte [rsi + rcx - 1], 10
    jne     .pet_7
    dec     rcx
.pet_7:
    cmp     rcx, 7
    jb      .pet_no
    cmp     dword [rsi + rcx - 7], 0x6968743c
    jne     .pet_no
    cmp     dword [rsi + rcx - 4], 0x3e6b6e69
    sete    al
    movzx   eax, al
    ret
.pet_no:
    xor     eax, eax
    ret

.por_think_dn:
    mov     rax, [rbx + HC_PROMPT_PTR]
    mov     [r15 + HREQ_PROMPT_PTR], rax
    mov     rcx, [rbx + HC_PROMPT_LEN]
    mov     [r15 + HREQ_PROMPT_LEN], rcx
    cmp     rcx, [rbx + HC_PROMPT_CAP]
    jae     .por_nonul
    mov     byte [rax + rcx], 0
.por_nonul:
    mov     eax, [r15 + HREQ_FLAGS]
    mov     ecx, eax
    and     ecx, 1
    mov     [rbx + HC_IS_STREAM], ecx
    shr     eax, 1
    and     eax, 1
    mov     [rbx + HC_INCLUDE_USAGE], eax

    cmp     dword [rbx + HC_MODEL_LEN], 0
    jne     .por_ok
    mov     rcx, [rsp + 56]
    mov     edx, [rcx + HSRV_MODEL_ID_LEN]
    cmp     edx, 31
    jbe     .por_mlok
    mov     edx, 31
.por_mlok:
    mov     [rbx + HC_MODEL_LEN], edx
    lea     rdi, [rbx + HC_MODEL_BUF]
    mov     rsi, [rcx + HSRV_MODEL_ID_PTR]
    call    _http_memcpy
.por_ok:
    mov     eax, 1
    jmp     .por_ret
.por_bad:
    xor     eax, eax
.por_ret:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 4. Token-ID Qwen3 Streaming DFA (<think>/<tool_call>), UTF-8 Buffering & SSE
; ============================================================================

; INTERNAL: _http_utf8_stream_filter(conn [rdi], in [rsi], in_len [edx], out [rcx], out_cap [r8d]) -> eax
_http_utf8_stream_filter:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    mov     r14, rcx
    xor     r9d, r9d
    xor     r10d, r10d
    lea     r11, [rel http_utf8d]

.usf_lp:
    cmp     r10d, r13d
    jae     .usf_done
    movzx   eax, byte [r12 + r10]
    mov     ecx, [rbx + HC_UTF8_STATE]
    movzx   edx, byte [r11 + rax]
    add     ecx, edx
    movzx   ecx, byte [r11 + 256 + rcx]
    cmp     ecx, 12
    je      .usf_rej
    test    ecx, ecx
    jnz     .usf_pend

    and     dword [rbx + HC_UTF8_STATE], 0
    mov     edx, [rbx + HC_UTF8_PEND_LEN]
    test    edx, edx
    jz      .usf_p1
    push    rax
    xor     ecx, ecx
.usf_fl:
    cmp     ecx, edx
    jae     .usf_fld
    cmp     r9d, r8d
    jae     .usf_fld
    mov     al, [rbx + HC_UTF8_PEND + rcx]
    mov     [r14 + r9], al
    inc     r9d
    inc     ecx
    jmp     .usf_fl
.usf_fld:
    and     dword [rbx + HC_UTF8_PEND_LEN], 0
    pop     rax
.usf_p1:
    cmp     r9d, r8d
    jae     .usf_nx
    mov     [r14 + r9], al
    inc     r9d
    jmp     .usf_nx
.usf_pend:
    mov     [rbx + HC_UTF8_STATE], ecx
    mov     edx, [rbx + HC_UTF8_PEND_LEN]
    cmp     edx, 3
    jae     .usf_nx
    mov     [rbx + HC_UTF8_PEND + rdx], al
    inc     edx
    mov     [rbx + HC_UTF8_PEND_LEN], edx
    jmp     .usf_nx
.usf_rej:
    and     dword [rbx + HC_UTF8_STATE], 0
    and     dword [rbx + HC_UTF8_PEND_LEN], 0
    lea     edx, [r9d + 3]
    cmp     edx, r8d
    ja      .usf_nx
    mov     byte [r14 + r9],     0xEF
    mov     byte [r14 + r9 + 1], 0xBF
    mov     byte [r14 + r9 + 2], 0xBD
    add     r9d, 3
.usf_nx:
    inc     r10d
    jmp     .usf_lp
.usf_done:
    mov     eax, r9d
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_sse_ensure_hdr(conn [rdi])
_http_sse_ensure_hdr:
    cmp     dword [rdi + HC_SSE_HDR_SENT], 0
    jne     .seh_done
    mov     dword [rdi + HC_SSE_HDR_SENT], 1
    push    byte SID_HDR_200_SSE_KA
    pop     rsi
    cmp     dword [rdi + HC_KEEP_ALIVE], 0
    jne     _http_tx_s
    inc     esi                         ; SID_HDR_200_SSE_CL
    jmp     _http_tx_s
.seh_done:
    ret

; INTERNAL: _http_sse_emit_chunked_frame(conn [rdi], payload [rsi], len [rdx])
_http_sse_emit_chunked_frame:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    _http_sse_ensure_hdr
    mov     rdi, rsp
    mov     rsi, r13
    mov     edx, 16
    call    _http_u64_to_base
    mov     word [rsp + rax], 0x0A0D
    lea     rdx, [rax + 2]
    mov     rdi, rbx
    mov     rsi, rsp
    call    _http_tx_append
    mov     rsi, r12
    mov     rdx, r13
    call    _http_tx_append
    push    byte SID_CRLF
    pop     rsi
    call    _http_tx_s
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_sse_write_prefix(conn [rdi], bw [rsi]) -> preserves rdi=bw!
; Also entry _http_write_json_prefix(conn [rdi], bw [rsi], is_sse [edx])
_http_sse_write_prefix:
    push    byte 1
    pop     rdx
_http_write_json_prefix:
    push    rbx
    mov     rbx, rdi
    mov     rdi, rsi                    ; bw stays in rdi throughout!
    xor     eax, eax
    cmp     dword [rbx + HC_ENDPOINT], HTTP_EP_CHAT
    setne   al                          ; bit0 = is_cmpl
    test    edx, edx
    jnz     .swp_tbl
    or      al, 2                       ; bit1 = is_ns
.swp_tbl:
    lea     rcx, [rel .swp_sids]
    movzx   esi, byte [rcx + rax*2]
    movzx   ecx, byte [rcx + rax*2 + 1]
    push    rcx
    call    _http_bw_s
    mov     esi, [rbx + HC_REQ_ID_NUM]
    call    _http_bw_u64
    pop     rsi
    call    _http_bw_s
    mov     rsi, [rbx + HC_CREATED_SEC]
    call    _http_bw_u64
    push    byte SID_J_MODEL
    pop     rsi
    call    _http_bw_s
    lea     rsi, [rbx + HC_MODEL_BUF]
    mov     edx, [rbx + HC_MODEL_LEN]
    call    _http_bw_jstr
    pop     rbx
    ret
section .rodata
.swp_sids:
    db SID_SSE_DATA_P1, SID_SSE_OBJ_CHAT
    db SID_SSE_CMPL_P1, SID_SSE_OBJ_CMPL
    db SID_NS_DATA_P1,  SID_NS_CHAT_OBJ
    db SID_NS_CMPL_P1,  SID_NS_CMPL_OBJ
section .text

; INTERNAL: _http_bw_usage_fields(bw [rdi], ev [rsi], end_sid [edx])
_http_bw_usage_fields:
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13d, edx
    mov     esi, [r12 + HTOK_PROMPT_TOKS]
    call    _http_bw_u64
    push    byte SID_J_U_COMP
    pop     rsi
    call    _http_bw_s
    mov     esi, [r12 + HTOK_COMPL_TOKS]
    call    _http_bw_u64
    push    byte SID_J_U_TOT
    pop     rsi
    call    _http_bw_s
    mov     esi, [r12 + HTOK_PROMPT_TOKS]
    add     esi, [r12 + HTOK_COMPL_TOKS]
    call    _http_bw_u64
    push    byte SID_J_U_DET
    pop     rsi
    call    _http_bw_s
    mov     esi, [r12 + HTOK_CACHED_TOKS]
    call    _http_bw_u64
    mov     esi, r13d
    call    _http_bw_s
    pop     r13
    pop     r12
    ret

; INTERNAL: _http_emit_text_piece(conn [rdi], text [rsi], len [edx], is_reasoning [ecx])
_http_emit_text_piece:
    test    edx, edx
    jz      .etp_done
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 1064                   ; [0..23]=bw, [24..1047]=frame(1024B)
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    mov     r14d, ecx

    cmp     dword [rbx + HC_IS_STREAM], 0
    je      .etp_ns

    mov     rdi, rsp
    lea     rsi, [rsp + 24]
    mov     edx, 1024
    call    _http_bw_init

    mov     rdi, rbx
    mov     rsi, rsp
    call    _http_sse_write_prefix      ; returns rdi = rsp (bw)!

    push    byte SID_J_CH_TEXT
    pop     rsi
    push    byte SID_J_CH_TEXT_FIN_NULL
    pop     rax
    cmp     dword [rbx + HC_ENDPOINT], HTTP_EP_CHAT
    jne     .etp_sf
    push    byte SID_J_CH_DELTA_C
    pop     rsi
    push    byte SID_J_CH_FIN_NULL
    pop     rax
    test    r14d, r14d
    jz      .etp_sf
    inc     esi                         ; SID_J_CH_DELTA_R
.etp_sf:
    push    rax
    call    _http_bw_s
    mov     rsi, r12
    mov     edx, r13d
    call    _http_bw_jstr
    pop     rsi
    call    _http_bw_s
    mov     rdi, rbx
    lea     rsi, [rsp + 24]
    mov     rdx, [rsp + BW_POS]
    call    _http_sse_emit_chunked_frame
    jmp     .etp_ret

.etp_ns:
    mov     eax, [rbx + HC_ACC_CONT_LEN]
    mov     ecx, HTTP_ACCUM_CONTENT_SZ
    mov     rdi, [rbx + HC_ACC_CONT_PTR]
    lea     r8, [rbx + HC_ACC_CONT_LEN]
    test    r14d, r14d
    jz      .etp_nscp
    mov     eax, [rbx + HC_ACC_REAS_LEN]
    mov     ecx, HTTP_ACCUM_REASON_SZ
    mov     rdi, [rbx + HC_ACC_REAS_PTR]
    lea     r8, [rbx + HC_ACC_REAS_LEN]
.etp_nscp:
    sub     ecx, eax
    cmp     r13d, ecx
    cmova   r13d, ecx
    add     rdi, rax
    mov     rsi, r12
    mov     edx, r13d
    call    _http_memcpy
    add     [r8], r13d
.etp_ret:
    add     rsp, 1064
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.etp_done:
    ret

; INTERNAL: _http_flush_tool_call(conn [rdi])
; Uses 32 KiB HC_ACC_TOOLS_PTR directly for both SSE and non-streaming -> supports full 16 KiB tool calls!
_http_flush_tool_call:
    push    rbx
    push    rbp
    push    r12
    push    r15
    ; [0..23]=bw, [24]=ns, [32]=ne, [40]=as, [48]=ae, [56]=nlen, [64..191]=name(128B)
    sub     rsp, 200

    mov     rbx, rdi
    mov     r12, [rbx + HC_TOOL_BUF]
    mov     ebp, [rbx + HC_TOOL_LEN]
    add     rbp, r12
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     r12, rax
    mov     rdi, r12
    mov     rsi, rbp
    push    byte SID_K_NAME
    pop     rdx
    lea     rcx, [rsp + 24]
    lea     r8, [rsp + 32]
    call    _jp_obj_find_key
    test    rax, rax
    jz      .ftc_fb
    mov     rdi, rax
    mov     rsi, rbp
    call    _jp_skip_ws
    cmp     rax, rbp
    jne     .ftc_fb
    mov     rdi, [rsp + 24]
    test    rdi, rdi
    jz      .ftc_fb
    cmp     byte [rdi], '"'
    jne     .ftc_fb
    mov     rsi, rbp
    lea     rdx, [rsp + 64]
    mov     ecx, 128
    lea     r8, [rsp + 56]
    call    _jp_unescape_str
    test    rax, rax
    jz      .ftc_fb
    cmp     qword [rsp + 56], 0
    je      .ftc_fb

    mov     rdi, r12
    mov     rsi, rbp
    push    byte SID_K_ARGUMENTS
    pop     rdx
    lea     rcx, [rsp + 40]
    lea     r8, [rsp + 48]
    call    _jp_obj_find_key
    cmp     qword [rsp + 40], 0
    jne     .ftc_ab
    lea     rax, [rel s_empty_obj]
    mov     [rsp + 40], rax
    lea     rax, [rax + 2]
    mov     [rsp + 48], rax
.ftc_ab:
    mov     r15, [rbx + HC_ACC_TOOLS_PTR]
    mov     rdi, rsp
    mov     rsi, r15
    mov     edx, HTTP_ACCUM_TOOLS_SZ
    call    _http_bw_init
    cmp     dword [rbx + HC_IS_STREAM], 0
    je      .ftc_ns_pre
    mov     rdi, rbx
    mov     rsi, rsp
    call    _http_sse_write_prefix
    push    byte SID_J_CH_DELTA_T
    pop     rsi
    call    _http_bw_s
    jmp     .ftc_body
.ftc_ns_pre:
    mov     eax, [rbx + HC_ACC_TOOLS_LEN]
    mov     [rsp + BW_POS], rax
    test    eax, eax
    jz      .ftc_body
    cmp     eax, HTTP_ACCUM_TOOLS_SZ - 32
    jae     .ftc_fb
    mov     byte [r15 + rax], ','
    inc     qword [rsp + BW_POS]
.ftc_body:
    push    byte SID_TC_P1
    pop     rsi
    call    _http_bw_s
    mov     esi, [rbx + HC_TOOL_IDX]
    call    _http_bw_u64
    push    byte SID_TC_P2
    pop     rsi
    call    _http_bw_s
    mov     esi, [rbx + HC_REQ_ID_NUM]
    call    _http_bw_u64
    mov     rax, [rsp + BW_POS]
    cmp     rax, HTTP_ACCUM_TOOLS_SZ - 64
    jae     .ftc_fb
    mov     byte [r15 + rax], '_'
    inc     qword [rsp + BW_POS]
    mov     esi, [rbx + HC_TOOL_IDX]
    call    _http_bw_u64
    push    byte SID_TC_P3
    pop     rsi
    call    _http_bw_s
    lea     rsi, [rsp + 64]
    mov     rdx, [rsp + 56]
    call    _http_bw_jstr
    push    byte SID_TC_P4
    pop     rsi
    call    _http_bw_s
    mov     rsi, [rsp + 40]
    mov     rdx, [rsp + 48]
    sub     rdx, rsi
    cmp     byte [rsi], '"'
    jne     .ftc_esc_args
    cmp     rdx, 2
    jb      .ftc_esc_args
    inc     rsi
    sub     rdx, 2
    call    _http_bw_app
    jmp     .ftc_p5
.ftc_esc_args:
    call    _http_bw_jstr
.ftc_p5:
    cmp     qword [rsp + BW_POS], HTTP_ACCUM_TOOLS_SZ - 48
    jae     .ftc_fb
    push    byte SID_TC_P5
    pop     rsi
    call    _http_bw_s
    inc     dword [rbx + HC_TOOL_IDX]
    mov     dword [rbx + HC_HAD_TOOLS], 1
    cmp     dword [rbx + HC_IS_STREAM], 0
    je      .ftc_ns_dn
    push    byte SID_J_CH_TOOL_END
    pop     rsi
    call    _http_bw_s
    mov     rdi, rbx
    mov     rsi, r15
    mov     rdx, [rsp + BW_POS]
    call    _http_sse_emit_chunked_frame
    jmp     .ftc_clr
.ftc_ns_dn:
    mov     eax, [rsp + BW_POS]
    mov     [rbx + HC_ACC_TOOLS_LEN], eax
    jmp     .ftc_clr

.ftc_fb:
    mov     rdi, rbx
    mov     rsi, [rbx + HC_TOOL_BUF]
    mov     edx, [rbx + HC_TOOL_LEN]
    xor     ecx, ecx
    call    _http_emit_text_piece
.ftc_clr:
    and     dword [rbx + HC_TOOL_LEN], 0
    add     rsp, 200
    pop     r15
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _http_utf8_flush_pend(conn [rdi])
_http_utf8_flush_pend:
    cmp     dword [rdi + HC_UTF8_PEND_LEN], 0
    je      .ufp_dn
    and     qword [rdi + HC_UTF8_STATE], 0
    mov     ecx, [rdi + HC_THINK_STATE]
    cmp     ecx, HDFA_TOOL
    je      .ufp_dn
    lea     rsi, [rel http_fffd]
    mov     edx, 3
    jmp     _http_emit_text_piece
.ufp_dn:
    ret

; INTERNAL: _http_flush_stop_hold(conn [rdi])
_http_flush_stop_hold:
    mov     edx, [rdi + HC_STOP_HOLD_LEN]
    test    edx, edx
    jz      .fsh_dn
    and     dword [rdi + HC_STOP_HOLD_LEN], 0
    lea     rsi, [rdi + HC_STOP_HOLD]
    xor     ecx, ecx                    ; is_reasoning = 0 (always HDFA_CONTENT!)
    jmp     _http_emit_text_piece
.fsh_dn:
    ret

; INTERNAL: _http_content_stop_filter(srv [rdi], conn [rsi], conn_idx [edx],
;                                     piece [rcx], piece_len [r8d], ev [r9]) -> eax (0 cont, 1 done/closed)
; Enforces HREQ_STOP_PTRS strictly in HDFA_CONTENT (vllm #64088).
_http_content_stop_filter:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 184                    ; [0..95]=buf, [96..159]=ev_copy, [160]=srv, [168]=ev, [176]=cidx
    mov     [rsp + 160], rdi
    mov     rbx, rsi
    mov     [rsp + 176], edx
    mov     [rsp + 168], r9
    mov     r12, rcx
    mov     r13d, r8d

    cld
    mov     ebp, [rbx + HC_STOP_HOLD_LEN]
    mov     rdi, rsp
    lea     rsi, [rbx + HC_STOP_HOLD]
    mov     ecx, ebp
    rep     movsb
    mov     eax, 96
    sub     eax, ebp
    cmp     r13d, eax
    cmova   r13d, eax
    mov     rsi, r12
    mov     ecx, r13d
    rep     movsb
    add     ebp, r13d                   ; ebp = total_len

    mov     r14d, 0xFFFFFFFF            ; best_pos
    xor     r15d, r15d                  ; stop index
.csf_slp:
    cmp     r15d, [rbx + HC_N_STOP]
    jae     .csf_res
    mov     ecx, [rbx + HC_STOP_LENS + r15*4]
    test    ecx, ecx
    jz      .csf_snx
    cmp     ecx, ebp
    ja      .csf_snx
    mov     r8d, ebp
    sub     r8d, ecx
    mov     eax, r15d
    shl     eax, 5
    lea     r9, [rbx + HC_STOP_BUF + rax]
    xor     edx, edx
.csf_plp:
    cmp     edx, r8d
    ja      .csf_snx
    cmp     edx, r14d
    jae     .csf_snx
    lea     r11, [rsp + rdx]
    xor     r10d, r10d
.csf_clp:
    mov     al, [r11 + r10]
    cmp     al, [r9 + r10]
    jne     .csf_pnx
    inc     r10d
    cmp     r10d, ecx
    jb      .csf_clp
    mov     r14d, edx
    jmp     .csf_snx
.csf_pnx:
    inc     edx
    jmp     .csf_plp
.csf_snx:
    inc     r15d
    jmp     .csf_slp

.csf_res:
    cmp     r14d, 0xFFFFFFFF
    je      .csf_nohit

    and     dword [rbx + HC_STOP_HOLD_LEN], 0
    mov     dword [rbx + HC_STOP_HIT], 1
    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, r14d
    xor     ecx, ecx
    call    _http_emit_text_piece       ; no-op when edx==0!
    cld
    lea     rdi, [rsp + 96]
    mov     rsi, [rsp + 168]
    mov     ecx, HTOK_SIZE / 8
    rep     movsq
    mov     eax, [rsp + 96 + HTOK_FLAGS]
    and     eax, ~(HTTP_TOK_FINISH_LENGTH | HTTP_TOK_FINISH_TOOL_CALLS)
    or      eax, HTTP_TOK_DONE | HTTP_TOK_FINISH_STOP
    mov     [rsp + 96 + HTOK_FLAGS], eax
    mov     rdi, [rsp + 160]
    mov     rsi, rbx
    mov     edx, [rsp + 176]
    lea     rcx, [rsp + 96]
    call    _http_finish_generation
    mov     eax, 1
    jmp     .csf_ret

.csf_nohit:
    mov     ecx, [rbx + HC_STOP_MAX_LEN]
    test    ecx, ecx
    jz      .csf_k0
    dec     ecx
.csf_k0:
    cmp     ecx, ebp
    cmova   ecx, ebp
    mov     r14d, ebp
    sub     r14d, ecx
.csf_u8:
    test    r14d, r14d
    jz      .csf_u8_dn
    cmp     r14d, ebp
    jae     .csf_u8_dn
    movzx   eax, byte [rsp + r14]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .csf_u8_dn
    dec     r14d
    inc     ecx
    jmp     .csf_u8
.csf_u8_dn:
    mov     [rbx + HC_STOP_HOLD_LEN], ecx
    cld
    lea     rdi, [rbx + HC_STOP_HOLD]
    lea     rsi, [rsp + r14]
    rep     movsb
    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, r14d
    xor     ecx, ecx
    call    _http_emit_text_piece       ; no-op when edx==0!
    xor     eax, eax
    test    r14d, r14d
    jz      .csf_ret
    cmp     dword [rbx + HC_IS_STREAM], 0
    je      .csf_ret
    mov     rdi, [rsp + 160]
    mov     rsi, rbx
    mov     edx, [rsp + 176]
    call    _http_conn_flush_tx
.csf_ret:
    add     rsp, 184
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _http_finish_generation(srv [rdi], conn [rsi], conn_idx [edx], ev [rcx])
_http_finish_generation:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 568                    ; [0..23]=bw, [24..535]=scratch(512B), [536]=fin_cstr

    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    mov     r14, rcx

    mov     rdi, r12
    call    _http_utf8_flush_pend
.fg_ct:
    mov     rdi, r12
    call    _http_flush_stop_hold
    cmp     dword [r12 + HC_THINK_STATE], HDFA_TOOL
    jne     .fg_rsn
    mov     rdi, r12
    call    _http_flush_tool_call
    and     dword [r12 + HC_THINK_STATE], 0

.fg_rsn:
    push    byte SID_FIN_STOP
    pop     rax
    cmp     dword [r12 + HC_STOP_HIT], 0
    jne     .fg_rset
    test    dword [r14 + HTOK_FLAGS], HTTP_TOK_FINISH_LENGTH
    jz      .fg_r2
    inc     eax                         ; SID_FIN_LENGTH
    jmp     .fg_rset
.fg_r2:
    test    dword [r14 + HTOK_FLAGS], HTTP_TOK_FINISH_TOOL_CALLS
    jnz     .fg_r3
    cmp     dword [r12 + HC_HAD_TOOLS], 0
    je      .fg_rset
.fg_r3:
    add     eax, 2                      ; SID_FIN_TOOLS
.fg_rset:
    mov     [rsp + 536], eax

    mov     rdi, rsp
    lea     rsi, [rsp + 24]
    mov     edx, 512
    call    _http_bw_init

    cmp     dword [r12 + HC_IS_STREAM], 0
    je      .fg_ns

    mov     rdi, r12
    mov     rsi, rsp
    call    _http_sse_write_prefix
    push    byte SID_J_CH_DONE_D
    pop     rsi
    cmp     dword [r12 + HC_ENDPOINT], HTTP_EP_CHAT
    je      .fg_sd1
    inc     esi                         ; SID_J_CH_DONE_T
.fg_sd1:
    call    _http_bw_s
    mov     esi, [rsp + 536]
    call    _http_bw_s
    push    byte SID_J_CH_DONE_END
    pop     rsi
    call    _http_bw_s
    call    .fg_sse_emit

    cmp     dword [r12 + HC_INCLUDE_USAGE], 0
    je      .fg_sdone
    and     qword [rsp + BW_POS], 0
    mov     rdi, r12
    mov     rsi, rsp
    call    _http_sse_write_prefix
    push    byte SID_J_USAGE_SSE_CH
    pop     rsi
    call    _http_bw_s
    mov     rsi, r14
    push    byte SID_J_U_SSE_END
    pop     rdx
    call    _http_bw_usage_fields
    call    .fg_sse_emit

.fg_sdone:
    mov     rdi, r12
    call    _http_sse_ensure_hdr
    push    byte SID_SSE_DONE_CHUNK
    pop     rsi
    call    _http_tx_s
    jmp     .fg_flush

.fg_sse_emit:
    mov     rdi, r12
    lea     rsi, [rsp + 24 + 8]
    mov     rdx, [rsp + BW_POS + 8]
    jmp     _http_sse_emit_chunked_frame
.fg_tx_bw:
    mov     rdi, r12
    lea     rsi, [rsp + 24 + 8]
    mov     rdx, [rsp + BW_POS + 8]
    jmp     _http_tx_append

.fg_ns:
    mov     eax, 256
    mov     [r12 + HC_TX_LEN], rax
    mov     [r12 + HC_TX_SENT], rax
    and     qword [rsp + BW_POS], 0
    mov     rdi, r12
    mov     rsi, rsp
    xor     edx, edx
    call    _http_write_json_prefix
    call    .fg_tx_bw

    cmp     dword [r12 + HC_ENDPOINT], HTTP_EP_CHAT
    jne     .fg_ns_cmpl
    push    byte SID_NS_CHAT_MSG
    pop     rsi
    call    _http_tx_s
    mov     rsi, [r12 + HC_ACC_CONT_PTR]
    mov     edx, [r12 + HC_ACC_CONT_LEN]
    call    _http_tx_jstr
    cmp     dword [r12 + HC_ACC_REAS_LEN], 0
    je      .fg_ns_q
    push    byte SID_NS_CHAT_REAS
    pop     rsi
    call    _http_tx_s
    mov     rsi, [r12 + HC_ACC_REAS_PTR]
    mov     edx, [r12 + HC_ACC_REAS_LEN]
    call    _http_tx_jstr
.fg_ns_q:
    push    byte SID_QUOTE
    pop     rsi
    call    _http_tx_s
    cmp     dword [r12 + HC_ACC_TOOLS_LEN], 0
    je      .fg_ns_cf
    push    byte SID_NS_CHAT_TOOLS
    pop     rsi
    call    _http_tx_s
    mov     rsi, [r12 + HC_ACC_TOOLS_PTR]
    mov     edx, [r12 + HC_ACC_TOOLS_LEN]
    call    _http_tx_append
    push    byte SID_RBRACK
    pop     rsi
    call    _http_tx_s
.fg_ns_cf:
    push    byte SID_NS_CHAT_FIN
    pop     rsi
    call    _http_tx_s
    jmp     .fg_ns_tail

.fg_ns_cmpl:
    push    byte SID_NS_CMPL_TXT
    pop     rsi
    call    _http_tx_s
    mov     rsi, [r12 + HC_ACC_CONT_PTR]
    mov     edx, [r12 + HC_ACC_CONT_LEN]
    call    _http_tx_jstr
    push    byte SID_NS_CMPL_FIN
    pop     rsi
    call    _http_tx_s

.fg_ns_tail:
    mov     esi, [rsp + 536]
    call    _http_tx_s
    push    byte SID_NS_CH_CLOSE
    pop     rsi
    call    _http_tx_s
    and     qword [rsp + BW_POS], 0
    mov     rdi, rsp
    push    byte SID_J_USAGE_NS
    pop     rsi
    call    _http_bw_s
    mov     rsi, r14
    push    byte SID_J_U_NS_END
    pop     rdx
    call    _http_bw_usage_fields
    call    .fg_tx_bw

    ; Build exact HTTP/1.1 200 header into scratch & prepend cleanly
    mov     r15, [r12 + HC_TX_LEN]
    sub     r15, [r12 + HC_TX_SENT]
    and     qword [rsp + BW_POS], 0
    mov     rdi, rsp
    mov     rsi, r15
    mov     edx, [r12 + HC_KEEP_ALIVE]
    call    _http_build_200_hdr

    mov     rax, [rsp + BW_POS]
    cmp     [r12 + HC_TX_SENT], rax
    jae     .fg_ns_inpl
    push    rax
    mov     rdi, r12
    lea     rsi, [rsp + 32]
    mov     rdx, rax
    call    _http_tx_append
    pop     rax
    mov     rcx, r15
    mov     rsi, [r12 + HC_TX_PTR]
    lea     rdi, [rsi + rax]
    add     rsi, rcx
    add     rdi, rcx
    dec     rsi
    dec     rdi
    std
    rep     movsb
    cld
    and     qword [r12 + HC_TX_SENT], 0
    jmp     .fg_ns_cph
.fg_ns_inpl:
    sub     [r12 + HC_TX_SENT], rax
.fg_ns_cph:
    mov     rdi, [r12 + HC_TX_PTR]
    add     rdi, [r12 + HC_TX_SENT]
    lea     rsi, [rsp + 24]
    mov     rdx, rax
    call    _http_memcpy

.fg_flush:
    mov     dword [r12 + HC_STATE], HCONN_WRITE_RESP
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    _http_conn_flush_tx

    add     rsp, 568
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _http_process_tok_event(srv [rdi], ev [rsi])
_http_process_tok_event:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 144                    ; 5 pushes + ret = 48B, +144 = 192B (16B ABI aligned!)

    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, [r12 + HTOK_CONN_IDX]
    cmp     r13w, [rbx + HSRV_MAX_CONNS]
    jae     .pte_ret
    mov     rdi, rbx
    mov     esi, r13d
    call    _http_conn_ptr
    mov     r14, rax
    cmp     dword [r14 + HC_FD], 0
    jl      .pte_ret
    mov     eax, [r12 + HTOK_CONN_GEN]
    cmp     eax, [r14 + HC_GEN]
    jne     .pte_ret
    mov     eax, [r14 + HC_STATE]
    cmp     eax, HCONN_WAIT_GEN
    je      .pte_ok
    cmp     eax, HCONN_STREAMING
    jne     .pte_ret
.pte_ok:
    cmp     dword [r14 + HC_STOP_HIT], 0
    jne     .pte_ret
    mov     dword [r14 + HC_STATE], HCONN_STREAMING

    test    dword [r12 + HTOK_FLAGS], HTTP_TOK_ERROR
    jz      .pte_ne
    mov     ecx, SID_ERR_503
    cmp     dword [rbx + HSRV_POISONED], 0
    je      .pte_e503
    mov     cl, SID_ERR_503_POISON
.pte_e503:
    mov     rdi, rbx
    mov     rsi, r14
    mov     edx, r13d
    call    _http_send_err_id
    jmp     .pte_ret

.pte_ne:
    mov     ebp, [r12 + HTOK_TOKEN_ID]
    cmp     dword [r14 + HC_ENDPOINT], HTTP_EP_CHAT
    jne     .pte_norm

    test    dword [rbx + HSRV_FLAGS], HTTP_CFG_DISABLE_THINK_DFA
    jnz     .pte_ctool
    cmp     ebp, [rbx + HSRV_TOK_THINK_OPEN]
    jne     .pte_tc
    cmp     dword [r14 + HC_THINK_STATE], HDFA_CONTENT
    jne     .pte_done
    mov     ecx, HDFA_THINK
    jmp     .pte_sw
.pte_tc:
    cmp     ebp, [rbx + HSRV_TOK_THINK_CLOSE]
    jne     .pte_ctool
    cmp     dword [r14 + HC_THINK_STATE], HDFA_THINK
    jne     .pte_done
    xor     ecx, ecx
    jmp     .pte_sw

.pte_ctool:
    test    dword [rbx + HSRV_FLAGS], HTTP_CFG_DISABLE_TOOL_DFA
    jnz     .pte_norm
    cmp     ebp, [rbx + HSRV_TOK_TOOL_OPEN]
    jne     .pte_tcl
    mov     ecx, HDFA_TOOL
    and     dword [r14 + HC_TOOL_LEN], 0
.pte_sw:
    push    rcx
    mov     rdi, r14
    call    _http_utf8_flush_pend
    cmp     dword [r14 + HC_THINK_STATE], HDFA_CONTENT
    jne     .pte_sws
    mov     rdi, r14
    call    _http_flush_stop_hold
.pte_sws:
    pop     rcx
    mov     [r14 + HC_THINK_STATE], ecx
    jmp     .pte_done
.pte_tcl:
    cmp     ebp, [rbx + HSRV_TOK_TOOL_CLOSE]
    jne     .pte_norm
    cmp     dword [r14 + HC_THINK_STATE], HDFA_TOOL
    jne     .pte_done
    and     qword [r14 + HC_UTF8_STATE], 0
    mov     rdi, r14
    call    _http_flush_tool_call
    and     dword [r14 + HC_THINK_STATE], 0
    jmp     .pte_flush_tx

.pte_norm:
    mov     edx, [r12 + HTOK_TEXT_LEN]
    cmp     edx, 32
    jbe     .pte_tl
    mov     edx, 32
.pte_tl:
    lea     rsi, [r12 + HTOK_TEXT]
    test    edx, edx
    jnz     .pte_hb
    test    dword [r12 + HTOK_FLAGS], HTTP_TOK_DONE
    jnz     .pte_done
    mov     rax, [rbx + HSRV_ON_DETOKENIZE]
    test    rax, rax
    jz      .pte_done
    mov     edi, ebp
    mov     rsi, rsp
    mov     edx, 64
    mov     rcx, [rbx + HSRV_USER_DATA]
    call    rax
    test    eax, eax
    jle     .pte_done
    cmp     eax, 64
    jbe     .pte_dc
    mov     eax, 64
.pte_dc:
    mov     edx, eax
    mov     rsi, rsp

.pte_hb:
    inc     qword [rbx + HSRV_TOTAL_TOKS]
    mov     rdi, r14
    lea     rcx, [rsp + 64]
    mov     r8d, 68
    call    _http_utf8_stream_filter
    test    eax, eax
    jz      .pte_done

    mov     ecx, [r14 + HC_THINK_STATE]
    cmp     ecx, HDFA_TOOL
    je      .pte_bt
    ; vllm #64088: Enforce stop sequences STRICTLY in HDFA_CONTENT (never in HDFA_THINK/HDFA_TOOL!)
    cmp     ecx, HDFA_CONTENT
    jne     .pte_emit_raw
    cmp     dword [r14 + HC_N_STOP], 0
    je      .pte_emit_raw
    mov     rdi, rbx
    mov     rsi, r14
    mov     edx, r13d
    lea     rcx, [rsp + 64]
    mov     r8d, eax
    mov     r9, r12
    call    _http_content_stop_filter
    test    eax, eax
    jnz     .pte_ret
    jmp     .pte_done
.pte_emit_raw:
    mov     rdi, r14
    lea     rsi, [rsp + 64]
    mov     edx, eax
    call    _http_emit_text_piece
    cmp     dword [r14 + HC_IS_STREAM], 0
    je      .pte_done
.pte_flush_tx:
    mov     rdi, rbx
    mov     rsi, r14
    mov     edx, r13d
    call    _http_conn_flush_tx
    test    eax, eax
    jnz     .pte_ret
    jmp     .pte_done

.pte_bt:
    mov     edx, [r14 + HC_TOOL_LEN]
    mov     ecx, HTTP_TOOL_BUF_SZ
    sub     ecx, edx
    cmp     eax, ecx
    cmova   eax, ecx
    cld
    mov     rdi, [r14 + HC_TOOL_BUF]
    add     rdi, rdx
    lea     rsi, [rsp + 64]
    mov     ecx, eax
    rep     movsb
    add     [r14 + HC_TOOL_LEN], eax

.pte_done:
    test    dword [r12 + HTOK_FLAGS], HTTP_TOK_DONE
    jz      .pte_ret
    mov     rdi, rbx
    mov     rsi, r14
    mov     edx, r13d
    mov     rcx, r12
    call    _http_finish_generation

.pte_ret:
    add     rsp, 144
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _http_drain_tok_ring(srv [rdi])
_http_drain_tok_ring:
    push    rbx
    push    r12
    mov     rbx, rdi
    sub     rsp, 16
    mov     edi, [rbx + HSRV_TOK_EFD]
    mov     rsi, rsp
    mov     edx, 8
    xor     eax, eax                    ; SYS_read
    syscall
    add     rsp, 16
    ; Full Store-Load barrier (LOCK XCHG) eliminates x86-64 TSO lost-wakeup window!
    xor     eax, eax
    xchg    [rbx + HSRV_TOK_EFD_ARMED], eax
.dtr_lp:
    mov     eax, [rbx + HSRV_TOK_TAIL]
    cmp     eax, [rbx + HSRV_TOK_HEAD]
    je      .dtr_done
    mov     r12d, eax
    and     eax, HTTP_TOK_RING_MASK
    shl     rax, 6
    add     rax, [rbx + HSRV_TOK_RING_PTR]
    mov     rdi, rbx
    mov     rsi, rax
    call    _http_process_tok_event
    inc     r12d
    sfence
    mov     [rbx + HSRV_TOK_TAIL], r12d
    jmp     .dtr_lp
.dtr_done:
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 5. RFC 9112 Hardened HTTP/1.1 Parser, Chunked Decoder, Auth & Router
; ============================================================================

_http_dispatch_body_ready:
    push    rbx
    push    r12
    push    r13
    sub     rsp, HREQ_SIZE              ; 3 pushes + ret = 32B, +160 = 192B (16B ABI aligned!)
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx

    inc     dword [r12 + HC_GEN]        ; unique gen per request (blocks stale tokens on keep-alive)
    inc     qword [rbx + HSRV_REQ_SEQ]
    mov     eax, [rbx + HSRV_REQ_SEQ]
    mov     [r12 + HC_REQ_ID_NUM], eax
    call    _http_now_sec
    mov     [r12 + HC_CREATED_SEC], rax
    and     dword [r12 + HC_MODEL_LEN], 0

    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    mov     rcx, rsp
    call    _http_parse_openai_req
    test    eax, eax
    jz      .dbr_400

    mov     eax, [r12 + HC_REQ_ID_NUM]
    mov     [rsp + HREQ_REQ_ID_NUM], eax
    inc     qword [rbx + HSRV_TOTAL_REQS]
    mov     dword [r12 + HC_STATE], HCONN_WAIT_GEN

    mov     rax, [rbx + HSRV_ON_REQUEST]
    test    rax, rax
    jz      .dbr_ring
    mov     rdi, rbx
    mov     rsi, rsp
    mov     rdx, [rbx + HSRV_USER_DATA]
    call    rax
    test    eax, eax
    js      .dbr_503
    mov     rdi, rbx
    call    _http_drain_tok_ring
    jmp     .dbr_ret

.dbr_ring:
    mov     eax, [rbx + HSRV_REQ_HEAD]
    mov     edx, eax
    sub     edx, [rbx + HSRV_REQ_TAIL]
    cmp     edx, HTTP_REQ_RING_CAP
    jae     .dbr_503
    mov     edx, eax
    and     edx, HTTP_REQ_RING_MASK
    imul    rdx, rdx, HREQ_SIZE
    add     rdx, [rbx + HSRV_REQ_RING_PTR]
    push    rax
    mov     rdi, rdx
    lea     rsi, [rsp + 8]
    mov     edx, HREQ_SIZE
    call    _http_memcpy
    pop     rax
    inc     eax
    sfence
    mov     [rbx + HSRV_REQ_HEAD], eax
    mov     edi, [rbx + HSRV_REQ_EFD]
    call    _http_efd_wake
    jmp     .dbr_ret

.dbr_400:
    xor     ecx, ecx
    jmp     .dbr_err
.dbr_503:
    push    byte SID_ERR_503
    pop     rcx
.dbr_err:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    _http_send_err_id
.dbr_ret:
    add     rsp, HREQ_SIZE
    pop     r13
    pop     r12
    pop     rbx
    ret

_http_body_append_grow:
    test    rcx, rcx
    jz      .bag_ok
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx

    mov     rax, [r12 + HC_BODY_LEN]
    add     rax, r14
    jc      .bag_413
    cmp     rax, [rbx + HSRV_MAX_BODY_BYTES]
    ja      .bag_413
    cmp     rax, [r12 + HC_BODY_CAP]
    jbe     .bag_cp

    mov     rcx, [r12 + HC_BODY_CAP]
.bag_glp:
    shl     rcx, 1
    cmp     rcx, rax
    jb      .bag_glp
    lea     rdi, [r12 + HC_BODY_PTR]
    mov     rsi, rcx
    mov     rdx, [r12 + HC_BODY_LEN]
    call    _http_buf_grow
    test    eax, eax
    js      .bag_413
.bag_cp:
    mov     rdi, [r12 + HC_BODY_PTR]
    add     rdi, [r12 + HC_BODY_LEN]
    mov     rsi, r13
    mov     rdx, r14
    call    _http_memcpy
    add     [r12 + HC_BODY_LEN], r14
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.bag_ok:
    xor     eax, eax
    ret
.bag_413:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    mov     eax, -1
    ret

; INTERNAL: _http_chunked_feed(srv [rdi], conn [rsi], data [rdx], len [rcx]) -> eax (1 done, 0 more, -1 400, -2 413), rdx=consumed
; Uses r15 = &conn[HC_CHK_STATE]: +0=state, +4=hex_cnt, +8=rem, +16=hex_acc, +24=skip_ext (all disp8!)
_http_chunked_feed:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    lea     r15, [rsi + HC_CHK_STATE]
    xor     ebp, ebp

.cf_lp:
    cmp     rbp, r14
    jae     .cf_more
    mov     eax, [r15]
    cmp     eax, 8
    jae     .cf_400
    lea     rcx, [rel .cf_jt]
    movsxd  rdx, dword [rcx + rax*4]
    add     rdx, rcx
    jmp     rdx
section .rodata
align 4
.cf_jt:
    dd .cf_sz - .cf_jt, .cf_data - .cf_jt, .cf_dcr - .cf_jt, .cf_dlf - .cf_jt
    dd .cf_tcr - .cf_jt, .cf_tlf - .cf_jt, .cf_sz_lf - .cf_jt, .cf_trl - .cf_jt
section .text

.cf_sz:
    movzx   eax, byte [r13 + rbp]
    inc     rbp
    cmp     al, 13
    je      .cf_sz_cr
    cmp     al, ';'
    je      .cf_ext
    cmp     dword [r15 + 24], 0
    jne     .cf_vbyte
    lea     ecx, [eax - '0']
    cmp     ecx, 10
    jb      .cf_hok
    or      eax, 32
    lea     ecx, [eax - 'a']
    cmp     ecx, 6
    jae     .cf_400
    add     ecx, 10
.cf_hok:
    cmp     dword [r15 + 4], 12
    jae     .cf_413
    mov     rax, [r15 + 16]
    shl     rax, 4
    or      rax, rcx
    mov     [r15 + 16], rax
    inc     dword [r15 + 4]
    jmp     .cf_lp
.cf_ext:
    mov     dword [r15 + 24], 1
    jmp     .cf_lp
.cf_sz_cr:
    cmp     dword [r15 + 4], 0
    je      .cf_400
    mov     dword [r15], 6
    jmp     .cf_lp
.cf_sz_lf:
    cmp     byte [r13 + rbp], 10
    jne     .cf_400
    inc     rbp
    mov     rax, [r15 + 16]
    test    rax, rax
    jz      .cf_last
    mov     rcx, [r12 + HC_BODY_LEN]
    add     rcx, rax
    jc      .cf_413
    cmp     rcx, [rbx + HSRV_MAX_BODY_BYTES]
    ja      .cf_413
    mov     [r15 + 8], rax
    mov     dword [r15], 1
    jmp     .cf_lp
.cf_last:
    mov     dword [r15], 4
    and     dword [r15 + 24], 0
    jmp     .cf_lp

.cf_data:
    mov     rax, r14
    sub     rax, rbp
    mov     rcx, [r15 + 8]
    cmp     rax, rcx
    cmova   rax, rcx
    push    rax
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [r13 + rbp]
    mov     rcx, rax
    call    _http_body_append_grow
    mov     r8d, eax
    pop     rax
    test    r8d, r8d
    js      .cf_413
    add     rbp, rax
    sub     [r15 + 8], rax
    jnz     .cf_lp
    mov     dword [r15], 2
    jmp     .cf_lp

.cf_dcr:
    cmp     byte [r13 + rbp], 13
    jne     .cf_400
    inc     rbp
    mov     dword [r15], 3
    jmp     .cf_lp
.cf_dlf:
    cmp     byte [r13 + rbp], 10
    jne     .cf_400
    inc     rbp
    xor     eax, eax
    mov     [r15], rax                  ; clears state + hex_cnt
    mov     [r15 + 16], rax             ; clears hex_acc
    mov     [r15 + 24], eax             ; clears skip_ext
    jmp     .cf_lp

.cf_tcr:
    movzx   eax, byte [r13 + rbp]
    inc     rbp
    cmp     al, 13
    jne     .cf_tgo
    mov     dword [r15], 5
    jmp     .cf_lp
.cf_trl:
    movzx   eax, byte [r13 + rbp]
    inc     rbp
    cmp     al, 13
    jne     .cf_vbyte
    or      dword [r15 + 24], 0x80000000
    mov     dword [r15], 5
    jmp     .cf_lp
.cf_tgo:
    mov     dword [r15], 7
.cf_vbyte:
    cmp     al, 0x20
    jae     .cf_vcnt
    cmp     al, 9
    jne     .cf_400
.cf_vcnt:
    inc     dword [r15 + 24]
    mov     eax, [r15 + 24]
    and     eax, 0x7FFFFFFF
    cmp     eax, 4096
    ja      .cf_400
    jmp     .cf_lp
.cf_tlf:
    cmp     byte [r13 + rbp], 10
    jne     .cf_400
    inc     rbp
    btr     dword [r15 + 24], 31
    jnc     .cf_tdone
    mov     dword [r15], 4
    jmp     .cf_lp
.cf_tdone:
    mov     eax, 1
    jmp     .cf_ret_rdx
.cf_more:
    xor     eax, eax
    jmp     .cf_ret_rdx
.cf_400:
    mov     eax, -1
    jmp     .cf_ret_rdx
.cf_413:
    mov     eax, -2
.cf_ret_rdx:
    mov     rdx, rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

_http_shift_hdr_buf:
    mov     eax, [rdi + HC_HDR_LEN]
    sub     eax, esi
    mov     [rdi + HC_HDR_LEN], eax
    test    eax, eax
    jz      .shb_done
    mov     rdx, [rdi + HC_HDR_BUF]
    lea     rsi, [rdx + rsi]
    mov     rdi, rdx
    mov     ecx, eax
    cld
    rep     movsb
.shb_done:
    ret

; INTERNAL: _http_send_200_json(srv [rdi], conn [rsi], conn_idx [edx], body [rcx], blen [r8])
_http_send_200_json:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 280                    ; [0..23]=bw, [24..279]=hdr(256B)
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    mov     r14, rcx
    mov     r15, r8
    mov     rdi, rsp
    lea     rsi, [rsp + 24]
    mov     edx, 256
    call    _http_bw_init
    mov     rsi, r15
    mov     edx, [r12 + HC_KEEP_ALIVE]
    call    _http_build_200_hdr
    mov     rdi, r12
    lea     rsi, [rsp + 24]
    mov     rdx, [rsp + BW_POS]
    call    _http_tx_append
    mov     rsi, r14
    mov     rdx, r15
    call    _http_tx_append
    mov     dword [r12 + HC_STATE], HCONN_WRITE_RESP
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    _http_conn_flush_tx
    add     rsp, 280
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; INTERNAL: _http_try_parse_hdr(srv [rdi], conn [rsi], conn_idx [edx])
_http_try_parse_hdr:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; [0]=method, [4]=hdr_end, [8]=path_p, [16]=path_len, [24]=cl_val

    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
    mov     r14, [r12 + HC_HDR_BUF]
    mov     r15d, [r12 + HC_HDR_LEN]
    cmp     r15d, 4
    jb      .tph_ret
    xor     ecx, ecx
    lea     edx, [r15d - 3]
.tph_fe:
    cmp     ecx, edx
    jae     .tph_cap
    cmp     dword [r14 + rcx], 0x0A0D0A0D
    je      .tph_got
    inc     ecx
    jmp     .tph_fe
.tph_cap:
    cmp     r15d, HTTP_HDR_BUF_SZ
    jae     .tph_400
    jmp     .tph_ret

.tph_got:
    lea     eax, [ecx + 4]
    mov     [rsp + 4], eax
    mov     [r12 + HC_HDR_END], eax
    xor     r15d, r15d                  ; bit0=has_cl, bit1=has_te, bit2=auth_ok
    mov     [rsp + 24], r15             ; cl_val = 0

    xor     ecx, ecx
.tph_ml:
    cmp     ecx, eax
    jae     .tph_400
    movzx   edx, byte [r14 + rcx]
    cmp     dl, ' '
    je      .tph_me
    cmp     dl, 0x20
    jb      .tph_400
    inc     ecx
    jmp     .tph_ml
.tph_me:
    test    ecx, ecx
    jz      .tph_400
    push    rcx
    mov     rdi, r14
    mov     rsi, rcx
    push    byte SID_T_METHODS
    pop     rdx
    call    _http_str_idx_ex
    pop     rcx
    test    eax, eax
    js      .tph_405
    inc     eax                         ; 1=GET, 2=POST, 3=OPTIONS
    mov     [rsp + 0], eax
    inc     ecx

    lea     rax, [r14 + rcx]
    mov     [rsp + 8], rax
    mov     r8d, ecx
    mov     r9d, -1
.tph_tl:
    cmp     ecx, [rsp + 4]
    jae     .tph_400
    movzx   edx, byte [r14 + rcx]
    cmp     dl, ' '
    je      .tph_te
    cmp     dl, 0x20
    jbe     .tph_400
    cmp     dl, 0x7F
    je      .tph_400
    cmp     dl, '?'
    jne     .tph_tn
    cmp     r9d, -1
    jne     .tph_tn
    mov     r9d, ecx
.tph_tn:
    inc     ecx
    jmp     .tph_tl
.tph_te:
    mov     eax, ecx
    cmp     r9d, -1
    cmovne  eax, r9d
    sub     eax, r8d
    jz      .tph_400
    mov     [rsp + 16], rax
    inc     ecx

    lea     eax, [ecx + 10]
    cmp     eax, [rsp + 4]
    ja      .tph_400
    cmp     word [r14 + rcx + 8], 0x0A0D
    jne     .tph_400
    mov     rax, [r14 + rcx]
    mov     rdx, 0x302E312F50545448     ; "HTTP/1.0"
    sub     rax, rdx
    jz      .tph_v0
    mov     rdx, 0x0100000000000000     ; diff to "HTTP/1.1"
    cmp     rax, rdx
    jne     .tph_400
    mov     eax, 1
.tph_v0:
    mov     [r12 + HC_KEEP_ALIVE], eax
    add     ecx, 10

    mov     ebp, [rsp + 4]
    sub     ebp, 2
.tph_hl:
    cmp     ecx, ebp
    jae     .tph_hdn
    movzx   eax, byte [r14 + rcx]
    cmp     al, ' '
    je      .tph_400
    cmp     al, 9
    je      .tph_400
    mov     r8d, ecx
.tph_hn:
    cmp     ecx, ebp
    jae     .tph_400
    movzx   eax, byte [r14 + rcx]
    cmp     al, ':'
    je      .tph_col
    cmp     al, 0x21
    jb      .tph_400
    cmp     al, 0x7F
    jae     .tph_400
    inc     ecx
    jmp     .tph_hn
.tph_col:
    mov     r9d, ecx
    cmp     r9d, r8d
    je      .tph_400
    inc     ecx
.tph_ows:
    cmp     ecx, ebp
    jae     .tph_400
    movzx   eax, byte [r14 + rcx]
    cmp     al, ' '
    je      .tph_oa
    cmp     al, 9
    jne     .tph_vs
.tph_oa:
    inc     ecx
    jmp     .tph_ows
.tph_vs:
    mov     r10d, ecx
.tph_hv:
    cmp     ecx, ebp
    jae     .tph_400
    movzx   eax, byte [r14 + rcx]
    cmp     al, 13
    je      .tph_hcr
    cmp     al, 10
    je      .tph_400
    cmp     al, 0x20
    jae     .tph_hvn
    cmp     al, 9
    jne     .tph_400
.tph_hvn:
    inc     ecx
    jmp     .tph_hv
.tph_hcr:
    cmp     byte [r14 + rcx + 1], 10
    jne     .tph_400
    mov     r11d, ecx
    add     ecx, 2
.tph_tr:
    cmp     r11d, r10d
    jbe     .tph_hd
    movzx   eax, byte [r14 + r11 - 1]
    cmp     al, ' '
    je      .tph_trd
    cmp     al, 9
    jne     .tph_hd
.tph_trd:
    dec     r11d
    jmp     .tph_tr

.tph_hd:
    push    rcx
    sub     r9d, r8d
    sub     r11d, r10d
    lea     rdi, [r14 + r8]
    mov     esi, r9d
    push    byte SID_T_HDRS
    pop     rdx
    call    _http_str_idx_ci
    test    eax, eax
    js      .tph_hnx
    lea     rdi, [r14 + r10]
    mov     esi, r11d
    test    eax, eax
    jz      .tph_hcl
    cmp     eax, 1
    je      .tph_hte
    cmp     eax, 2
    je      .tph_hconn
    cmp     dword [rbx + HSRV_API_KEY_LEN], 0
    je      .tph_hnx
    cmp     eax, 3
    jne     .tph_ctcmp
    cmp     esi, 7
    jb      .tph_hnx
    push    rdi
    push    rsi
    mov     esi, 7
    lea     rdx, [rel s_v_bearer]
    call    _http_streq_ci_cstr
    pop     rsi
    pop     rdi
    test    eax, eax
    jz      .tph_hnx
    add     rdi, 7
    sub     esi, 7
.tph_ctcmp:
    mov     rdx, [rbx + HSRV_API_KEY_PTR]
    mov     ecx, [rbx + HSRV_API_KEY_LEN]
    call    http_ct_memeq
    shl     eax, 2
    or      r15d, eax
    jmp     .tph_hnx

.tph_hcl:
    bts     r15d, 0
    jc      .tph_hb400
    test    esi, esi
    jz      .tph_hb400
    xor     rax, rax
    mov     r8, 0x1999999999999999
.tph_cll:
    movzx   edx, byte [rdi]
    inc     rdi
    sub     edx, '0'
    cmp     edx, 10
    jae     .tph_hb400
    cmp     rax, r8
    ja      .tph_hb400
    imul    rax, rax, 10
    add     rax, rdx
    jc      .tph_hb400
    dec     esi
    jnz     .tph_cll
    mov     [rsp + 8 + 24], rax
    jmp     .tph_hnx

.tph_hte:
    bts     r15d, 1
    jc      .tph_hb400
    lea     rdx, [rel s_v_chunked]
    call    _http_streq_ci_cstr
    test    eax, eax
    jz      .tph_hb400
    jmp     .tph_hnx

.tph_hconn:
    lea     r9, [rdi + rsi]
.tph_clp:
    cmp     rdi, r9
    jae     .tph_hnx
    mov     al, [rdi]
    cmp     al, ' '
    je      .tph_cs
    cmp     al, 9
    je      .tph_cs
    cmp     al, ','
    jne     .tph_ct
.tph_cs:
    inc     rdi
    jmp     .tph_clp
.tph_ct:
    mov     r8, rdi
.tph_ce:
    cmp     r8, r9
    jae     .tph_cg
    cmp     byte [r8], ','
    je      .tph_cg
    inc     r8
    jmp     .tph_ce
.tph_cg:
    mov     rsi, r8
.tph_ctr:
    mov     al, [rsi - 1]
    cmp     al, ' '
    je      .tph_ctd
    cmp     al, 9
    jne     .tph_cm
.tph_ctd:
    dec     rsi
    jmp     .tph_ctr
.tph_cm:
    sub     rsi, rdi
    push    r8
    push    r9
    push    byte SID_T_CONN_VALS
    pop     rdx
    call    _http_str_idx_ci
    pop     r9
    pop     rdi
    test    eax, eax
    js      .tph_clp
    mov     [r12 + HC_KEEP_ALIVE], eax
    test    eax, eax
    jnz     .tph_clp
    jmp     .tph_hnx

.tph_hnx:
    pop     rcx
    jmp     .tph_hl
.tph_hb400:
    pop     rcx
    jmp     .tph_400

.tph_hdn:
    mov     eax, r15d
    and     eax, 3
    cmp     eax, 3                      ; RFC 9112 §6.3: reject CL + TE!
    je      .tph_400

    mov     rdi, [rsp + 8]
    mov     rsi, [rsp + 16]
    push    byte SID_T_PATHS
    pop     rdx
    call    _http_str_idx_ex
    mov     ebp, eax

    cmp     dword [rsp + 0], 2
    je      .tph_cpost
    ; GET / OPTIONS: reject TE or non-zero CL!
    test    r15d, 2
    jnz     .tph_400
    cmp     qword [rsp + 24], 0
    jne     .tph_400
    cmp     dword [rsp + 0], 3
    jne     .tph_cget
    call    .tph_sh
    mov     dword [r12 + HC_STATE], HCONN_WRITE_RESP
    mov     rdi, r12
    push    byte SID_RESP_OPT
    pop     rsi
    call    _http_tx_s
    push    byte SID_KA_END
    pop     rsi
    cmp     dword [r12 + HC_KEEP_ALIVE], 0
    jne     .tph_oc
    inc     esi
.tph_oc:
    call    _http_tx_s
    lea     rax, [rel _http_conn_flush_tx]
    jmp     .tph_call3

.tph_cget:
    test    ebp, ebp
    js      .tph_404
    jz      .tph_gh
    cmp     ebp, 1
    jne     .tph_405
    call    .tph_chk_auth
    jc      .tph_401
    call    .tph_sh
    sub     rsp, 288
    mov     rdi, rsp
    lea     rsi, [rsp + 24]
    mov     edx, 256
    call    _http_bw_init
    push    byte SID_MODELS_P1
    pop     rsi
    call    _http_bw_s
    mov     rsi, [rbx + HSRV_MODEL_ID_PTR]
    mov     edx, [rbx + HSRV_MODEL_ID_LEN]
    call    _http_bw_jstr
    push    byte SID_MODELS_P2
    pop     rsi
    call    _http_bw_s
    lea     rcx, [rsp + 24]
    mov     r8, [rsp + BW_POS]
    call    .tph_s200
    add     rsp, 288
    jmp     .tph_ret
.tph_gh:
    call    .tph_sh
    cmp     dword [rbx + HSRV_POISONED], 0
    jne     .tph_503p
    lea     rcx, [rel http_resp_health_body]
    mov     r8d, 15
    call    .tph_s200
    jmp     .tph_ret
.tph_s200:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    jmp     _http_send_200_json

.tph_cpost:
    test    ebp, ebp
    js      .tph_404
    lea     eax, [ebp - 1]
    cmp     ebp, 2
    jb      .tph_405
    mov     [r12 + HC_ENDPOINT], eax
    call    .tph_chk_auth
    jc      .tph_401
    cmp     dword [rbx + HSRV_POISONED], 0
    jne     .tph_503p
    test    r15d, 3
    jz      .tph_400
    call    _http_now_ns
    mov     [r12 + HC_BODY_START_NS], rax
    test    r15d, 2
    jnz     .tph_pchk

    mov     rax, [rsp + 24]
    cmp     rax, [rbx + HSRV_MAX_BODY_BYTES]
    ja      .tph_413
    mov     [r12 + HC_CONTENT_LEN], rax
    cmp     rax, HTTP_RX_FAST_SZ
    jbe     .tph_clcp
    lea     rdi, [r12 + HC_BODY_PTR]
    lea     rsi, [rax + 64]
    xor     edx, edx
    call    _http_buf_grow
    test    eax, eax
    js      .tph_503
.tph_clcp:
    call    .tph_sh
    mov     dword [r12 + HC_STATE], HCONN_READ_BODY
    mov     eax, [r12 + HC_HDR_LEN]
    test    eax, eax
    jz      .tph_cldn
    mov     rcx, [r12 + HC_CONTENT_LEN]
    cmp     rax, rcx
    cmova   rax, rcx
    push    rax
    mov     rdi, [r12 + HC_BODY_PTR]
    mov     rsi, [r12 + HC_HDR_BUF]
    mov     rdx, rax
    call    _http_memcpy
    pop     rax
    mov     [r12 + HC_BODY_LEN], rax
    mov     rdi, r12
    mov     esi, eax
    call    _http_shift_hdr_buf
.tph_cldn:
    mov     rax, [r12 + HC_BODY_LEN]
    cmp     rax, [r12 + HC_CONTENT_LEN]
    jb      .tph_ret
.tph_crdy:
    lea     rax, [rel _http_dispatch_body_ready]
.tph_call3:
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    rax
    jmp     .tph_ret

.tph_pchk:
    mov     dword [r12 + HC_CHUNKED], 1
    call    .tph_sh
    mov     dword [r12 + HC_STATE], HCONN_READ_BODY
    mov     ecx, [r12 + HC_HDR_LEN]
    test    ecx, ecx
    jz      .tph_ret
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, [r12 + HC_HDR_BUF]
    call    _http_chunked_feed
    push    rax
    mov     rdi, r12
    mov     esi, edx
    call    _http_shift_hdr_buf
    pop     rax
    cmp     eax, 1
    je      .tph_crdy
    cmp     eax, -1
    je      .tph_400
    cmp     eax, -2
    je      .tph_413
    jmp     .tph_ret
.tph_sh:
    mov     rdi, r12
    mov     esi, [rsp + 12]             ; [rsp+4] before call
    jmp     _http_shift_hdr_buf
.tph_chk_auth:
    cmp     dword [rbx + HSRV_API_KEY_LEN], 0
    je      .tph_ca_ok
    test    r15d, 4
    jnz     .tph_ca_ok
    stc
    ret
.tph_ca_ok:
    clc
    ret

.tph_400:
    xor     ecx, ecx
    jmp     .tph_serr
.tph_413:
    push    byte SID_ERR_413
    jmp     .tph_ep
.tph_401:
    push    byte SID_ERR_401
    jmp     .tph_ep
.tph_404:
    push    byte SID_ERR_404
    jmp     .tph_ep
.tph_405:
    push    byte SID_ERR_405
    jmp     .tph_ep
.tph_503:
    push    byte SID_ERR_503
    jmp     .tph_ep
.tph_503p:
    push    byte SID_ERR_503_POISON
.tph_ep:
    pop     rcx
.tph_serr:
    lea     rax, [rel _http_send_err_id]
    jmp     .tph_call3
.tph_ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; INTERNAL: _http_on_conn_readable(srv [rdi], conn_idx [esi])
_http_on_conn_readable:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 4096
    mov     rbx, rdi
    mov     r12d, esi
    call    _http_conn_ptr
    mov     r13, rax
    cmp     dword [r13 + HC_FD], 0
    jl      .ocr_ret

.ocr_lp:
    mov     eax, [r13 + HC_STATE]
    cmp     eax, HCONN_READ_HDR
    je      .ocr_hdr
    cmp     eax, HCONN_READ_BODY
    je      .ocr_body
    mov     edx, HTTP_HDR_BUF_SZ
    sub     edx, [r13 + HC_HDR_LEN]
    jz      .ocr_mute
    mov     rsi, [r13 + HC_HDR_BUF]
    mov     eax, [r13 + HC_HDR_LEN]
    add     rsi, rax
    call    .ocr_rd
    test    rax, rax
    jz      .ocr_ret
    jg      .ocr_padd
    cmp     rax, -1
    je      .ocr_hclose
    jmp     .ocr_cl
.ocr_padd:
    add     [r13 + HC_HDR_LEN], eax
    jmp     .ocr_ret
.ocr_hclose:
    and     dword [r13 + HC_KEEP_ALIVE], 0
.ocr_mute:
    mov     ecx, [r13 + HC_EPOLL_OUT]
    or      ecx, 2
    mov     rdi, rbx
    mov     rsi, r13
    mov     edx, r12d
    call    _http_conn_set_epoll
    jmp     .ocr_ret

.ocr_hdr:
    mov     edx, HTTP_HDR_BUF_SZ
    sub     edx, [r13 + HC_HDR_LEN]
    jz      .ocr_400
    mov     rsi, [r13 + HC_HDR_BUF]
    mov     eax, [r13 + HC_HDR_LEN]
    add     rsi, rax
    call    .ocr_rd
    test    rax, rax
    jz      .ocr_ret
    js      .ocr_cl
    add     [r13 + HC_HDR_LEN], eax
    mov     rdi, rbx
    mov     rsi, r13
    mov     edx, r12d
    call    _http_try_parse_hdr
    cmp     dword [r13 + HC_FD], 0
    jl      .ocr_ret
    mov     eax, [r13 + HC_STATE]
    cmp     eax, HCONN_READ_HDR
    je      .ocr_lp
    cmp     eax, HCONN_READ_BODY
    je      .ocr_lp
    jmp     .ocr_ret

.ocr_body:
    cmp     dword [r13 + HC_CHUNKED], 0
    jne     .ocr_bchk
    mov     rdx, [r13 + HC_CONTENT_LEN]
    sub     rdx, [r13 + HC_BODY_LEN]
    jz      .ocr_bdn
    mov     rsi, [r13 + HC_BODY_PTR]
    add     rsi, [r13 + HC_BODY_LEN]
    call    .ocr_rd
    test    rax, rax
    jz      .ocr_ret
    js      .ocr_cl
    add     [r13 + HC_BODY_LEN], rax
    mov     rax, [r13 + HC_BODY_LEN]
    cmp     rax, [r13 + HC_CONTENT_LEN]
    jb      .ocr_body
.ocr_bdn:
    mov     rdi, rbx
    mov     rsi, r13
    mov     edx, r12d
    call    _http_dispatch_body_ready
    jmp     .ocr_ret

.ocr_bchk:
    mov     rsi, rsp
    mov     edx, 4096
    call    .ocr_rd
    test    rax, rax
    jz      .ocr_ret
    js      .ocr_cl
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    lea     rdx, [rsp + 8]
    mov     rcx, rax
    call    _http_chunked_feed
    mov     r8d, eax
    mov     r9, rdx
    pop     rcx
    cmp     r8d, 1
    je      .ocr_cdone
    cmp     r8d, -1
    je      .ocr_400
    cmp     r8d, -2
    je      .ocr_413
    jmp     .ocr_bchk
.ocr_cdone:
    sub     rcx, r9
    jz      .ocr_bdn
    cmp     rcx, HTTP_HDR_BUF_SZ
    ja      .ocr_bdn
    mov     rdi, [r13 + HC_HDR_BUF]
    lea     rsi, [rsp + r9]
    mov     rdx, rcx
    push    rcx
    call    _http_memcpy
    pop     rcx
    mov     [r13 + HC_HDR_LEN], ecx
    jmp     .ocr_bdn

; Local non-blocking read helper: rsi=buf, rdx=len -> rax (>0 bytes, 0 EAGAIN, -1 EOF, -2 err)
.ocr_rd:
    mov     edi, [r13 + HC_FD]
    xor     eax, eax                    ; SYS_read
    syscall
    cmp     rax, 0
    jg      .ocr_rd_ok
    je      .ocr_rd_eof
    cmp     rax, -HTTP_EINTR
    je      .ocr_rd
    cmp     rax, -HTTP_EAGAIN
    jne     .ocr_rd_err
    xor     eax, eax
    ret
.ocr_rd_err:
    push    byte -2
    pop     rax
    ret
.ocr_rd_eof:
    push    byte -1
    pop     rax
.ocr_rd_ok:
    ret

.ocr_400:
    xor     ecx, ecx
    jmp     .ocr_err
.ocr_413:
    push    byte SID_ERR_413
    pop     rcx
.ocr_err:
    mov     rdi, rbx
    mov     rsi, r13
    mov     edx, r12d
    call    _http_send_err_id
    jmp     .ocr_ret
.ocr_cl:
    mov     rdi, rbx
    mov     esi, r12d
    call    _http_conn_close
.ocr_ret:
    add     rsp, 4096
    pop     r13
    pop     r12
    pop     rbx
    ret

_http_accept_all:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 24
    mov     rbx, rdi
.acc_lp:
    mov     edi, [rbx + HSRV_LISTEN_FD]
    xor     esi, esi
    xor     edx, edx
    mov     r10d, HTTP_SOCK_NONBLOCK | HTTP_SOCK_CLOEXEC
    mov     eax, SYS_accept4
    syscall
    cmp     rax, 0
    jl      .acc_dn
    mov     r12d, eax

    mov     edi, r12d
    mov     esi, HTTP_IPPROTO_TCP
    mov     edx, HTTP_TCP_NODELAY
    call    _http_setsockopt_one

    xor     ecx, ecx
    movzx   edx, word [rbx + HSRV_MAX_CONNS]
.acc_f:
    cmp     ecx, edx
    jae     .acc_full
    mov     rdi, rbx
    mov     esi, ecx
    call    _http_conn_ptr
    cmp     dword [rax + HC_STATE], HCONN_FREE
    je      .acc_got
    inc     ecx
    jmp     .acc_f
.acc_full:
    mov     edi, r12d
    push    byte SYS_close
    pop     rax
    syscall
    jmp     .acc_lp
.acc_got:
    mov     r13, rax
    mov     [r13 + HC_FD], r12d
    inc     dword [r13 + HC_GEN]
    mov     dword [r13 + HC_STATE], HCONN_READ_HDR
    mov     dword [r13 + HC_KEEP_ALIVE], 1
    xor     eax, eax
    mov     [r13 + HC_EPOLL_OUT], rax   ; clears EPOLL_OUT + REQ_COUNT
    mov     [r13 + HC_HDR_LEN], rax     ; clears HDR_LEN + HDR_END
    mov     [r13 + HC_TX_LEN], rax
    mov     [r13 + HC_TX_SENT], rax
    push    rcx
    mov     rdi, r13
    call    _http_conn_free_req_dyn
    call    _http_now_ns
    mov     [r13 + HC_HDR_START_NS], rax
    pop     rcx

    mov     r8d, ecx                    ; slot index
    mov     edi, [rbx + HSRV_EPOLL_FD]
    mov     esi, HTTP_EPOLL_CTL_ADD
    mov     edx, r12d
    mov     ecx, HTTP_EPOLLIN | HTTP_EPOLLRDHUP
    call    _http_epoll_ctl
    test    rax, rax
    js      .acc_rf
    inc     dword [rbx + HSRV_ACTIVE_CONNS]
    jmp     .acc_lp
.acc_rf:
    mov     dword [r13 + HC_FD], -1
    mov     dword [r13 + HC_STATE], HCONN_FREE
    mov     edi, r12d
    push    byte SYS_close
    pop     rax
    syscall
    jmp     .acc_lp
.acc_dn:
    add     rsp, 24
    pop     r13
    pop     r12
    pop     rbx
    ret

_http_check_timeouts:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    call    _http_now_ns
    mov     r12, rax
    xor     r13d, r13d
    movzx   r14d, word [rbx + HSRV_MAX_CONNS]
.ct_lp:
    cmp     r13d, r14d
    jae     .ct_dn
    mov     rdi, rbx
    mov     esi, r13d
    call    _http_conn_ptr
    mov     ecx, [rax + HC_STATE]
    cmp     ecx, HCONN_READ_HDR
    je      .ct_h
    cmp     ecx, HCONN_READ_BODY
    je      .ct_b
    jmp     .ct_nx
.ct_h:
    mov     rdx, r12
    sub     rdx, [rax + HC_HDR_START_NS]
    cmp     dword [rax + HC_REQ_COUNT], 0
    je      .ct_h408
    cmp     dword [rax + HC_HDR_LEN], 0
    jne     .ct_h408
    cmp     rdx, [rbx + HSRV_BODY_TO_NS]
    jb      .ct_nx
    mov     rdi, rbx
    mov     esi, r13d
    call    _http_conn_close
    jmp     .ct_nx
.ct_h408:
    cmp     rdx, [rbx + HSRV_HDR_TO_NS]
    jb      .ct_nx
    jmp     .ct_s408
.ct_b:
    mov     rdx, r12
    sub     rdx, [rax + HC_BODY_START_NS]
    cmp     rdx, [rbx + HSRV_BODY_TO_NS]
    jb      .ct_nx
.ct_s408:
    mov     rdi, rbx
    mov     rsi, rax
    mov     edx, r13d
    push    byte SID_ERR_408
    pop     rcx
    call    _http_send_err_id
.ct_nx:
    inc     r13d
    jmp     .ct_lp
.ct_dn:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 6. Public Lifecycle, Event Loop & Lock-Free SPSC Ring API
; ============================================================================

; int64_t http_server_init(HttpServerCtx *srv [rdi], const HttpServerConfig *cfg [rsi])
http_server_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72

    test    rdi, rdi
    jz      .si_inv
    mov     rbx, rdi
    mov     rbp, rsi

    mov     rdi, rbx
    call    _http_srv_zero

    mov     word [rbx + HSRV_MAX_CONNS], HTTP_MAX_CONNS
    mov     qword [rbx + HSRV_MAX_BODY_BYTES], HTTP_DEFAULT_MAX_BODY
    mov     rax, HTTP_DEFAULT_HDR_TO_MS * 1000000
    mov     [rbx + HSRV_HDR_TO_NS], rax
    mov     rax, HTTP_DEFAULT_BODY_TO_MS * 1000000
    mov     [rbx + HSRV_BODY_TO_NS], rax
    lea     rax, [rel http_def_model]
    mov     [rbx + HSRV_MODEL_ID_PTR], rax
    mov     dword [rbx + HSRV_MODEL_ID_LEN], http_def_model_len
    lea     rsi, [rel http_def_toks]
    lea     rdi, [rbx + HSRV_TOK_THINK_OPEN]
    mov     ecx, 4
    rep     movsd

    mov     r12d, HTTP_LOOPBACK_BE
    xor     r13d, r13d
    test    rbp, rbp
    jz      .si_cfg_dn

    mov     eax, [rbp + HCFG_FLAGS]
    mov     [rbx + HSRV_FLAGS], eax
    mov     ecx, [rbp + HCFG_BIND_IPV4_BE]
    test    ecx, ecx
    jnz     .si_bs
    test    eax, HTTP_CFG_BIND_ANY
    jz      .si_bd
    xor     ecx, ecx
.si_bs:
    mov     r12d, ecx
.si_bd:
    movzx   r13d, word [rbp + HCFG_PORT]
    movzx   eax, word [rbp + HCFG_MAX_CONNS]
    test    eax, eax
    jz      .si_mco
    cmp     eax, HTTP_MAX_CONNS
    jbe     .si_mcs
    mov     eax, HTTP_MAX_CONNS
.si_mcs:
    mov     [rbx + HSRV_MAX_CONNS], ax
.si_mco:
    mov     rax, [rbp + HCFG_MAX_BODY_BYTES]
    test    rax, rax
    jz      .si_mbo
    mov     [rbx + HSRV_MAX_BODY_BYTES], rax
.si_mbo:
    mov     eax, [rbp + HCFG_HDR_TIMEOUT_MS]
    lea     rdx, [rbx + HSRV_HDR_TO_NS]
    call    .si_to
    mov     eax, [rbp + HCFG_BODY_TIMEOUT_MS]
    lea     rdx, [rbx + HSRV_BODY_TO_NS]
    call    .si_to
    mov     rax, [rbp + HCFG_MODEL_ID_PTR]
    mov     ecx, [rbp + HCFG_MODEL_ID_LEN]
    lea     rdx, [rbx + HSRV_MODEL_ID_PTR]
    lea     r8, [rbx + HSRV_MODEL_ID_LEN]
    call    .si_str
    mov     rax, [rbp + HCFG_API_KEY_PTR]
    mov     ecx, [rbp + HCFG_API_KEY_LEN]
    lea     rdx, [rbx + HSRV_API_KEY_PTR]
    lea     r8, [rbx + HSRV_API_KEY_LEN]
    call    .si_str
    lea     rsi, [rbp + HCFG_ON_REQUEST]
    lea     rdi, [rbx + HSRV_ON_REQUEST]
    mov     ecx, 3
    rep     movsq
    mov     rdi, rbx
    mov     esi, [rbp + HCFG_TOK_THINK_OPEN]
    mov     edx, [rbp + HCFG_TOK_THINK_CLOSE]
    mov     ecx, [rbp + HCFG_TOK_TOOL_OPEN]
    mov     r8d, [rbp + HCFG_TOK_TOOL_CLOSE]
    call    http_server_set_special_tokens
    jmp     .si_cfg_dn

.si_to:
    test    eax, eax
    jz      .si_lr
    imul    rax, rax, 1000000
    mov     [rdx], rax
.si_lr:
    ret
.si_str:
    test    rax, rax
    jz      .si_lr
    mov     [rdx], rax
    test    ecx, ecx
    jnz     .si_sl
    push    r8
    mov     rdi, rax
    call    _http_strlen
    pop     r8
    mov     ecx, eax
.si_sl:
    mov     [r8], ecx
    ret

.si_cfg_dn:
    movzx   r14d, word [rbx + HSRV_MAX_CONNS]
    mov     rax, r14
    imul    rax, rax, (HC_SIZE + HTTP_HDR_BUF_SZ + HTTP_RX_FAST_SZ + HTTP_PROMPT_FAST_SZ + HTTP_TX_FAST_SZ + HTTP_TOOL_BUF_SZ + HTTP_ACCUM_CONTENT_SZ + HTTP_ACCUM_REASON_SZ + HTTP_ACCUM_TOOLS_SZ)
    add     rax, (HTTP_REQ_RING_CAP * HREQ_SIZE + HTTP_TOK_RING_CAP * HTOK_SIZE + 8191)
    and     rax, ~4095
    mov     [rbx + HSRV_ARENA_BYTES], rax
    mov     rdi, rax
    call    _http_mmap_anon
    cmp     rax, -4095
    jae     .si_merr
    mov     [rbx + HSRV_ARENA_PTR], rax

    mov     [rbx + HSRV_CONNS_PTR], rax
    mov     rcx, r14
    imul    rcx, rcx, HC_SIZE
    add     rcx, 63
    and     rcx, ~63
    add     rax, rcx
    mov     [rbx + HSRV_REQ_RING_PTR], rax
    add     rax, ((HTTP_REQ_RING_CAP * HREQ_SIZE + 63) & ~63)
    mov     [rbx + HSRV_TOK_RING_PTR], rax
    add     rax, ((HTTP_TOK_RING_CAP * HTOK_SIZE + 63) & ~63)

    xor     ecx, ecx
    mov     rdi, [rbx + HSRV_CONNS_PTR]
.si_ci:
    cmp     ecx, r14d
    jae     .si_sock
    mov     dword [rdi + HC_FD], -1
    lea     rsi, [rel .si_slabs]
    xor     edx, edx
.si_slp:
    movzx   r8d, word [rsi + rdx*8]
    mov     r9d, [rsi + rdx*8 + 4]
    mov     [rdi + r8], rax
    add     rax, r9
    inc     edx
    cmp     edx, 8
    jb      .si_slp
    mov     r8, [rdi + HC_TX_FAST]
    mov     [rdi + HC_TX_PTR], r8
    mov     qword [rdi + HC_TX_CAP], HTTP_TX_FAST_SZ
    push    rax
    push    rcx
    call    _http_conn_free_req_dyn
    pop     rcx
    pop     rax
    add     rdi, HC_SIZE
    inc     ecx
    jmp     .si_ci
section .rodata
align 4
.si_slabs:
    dw HC_HDR_BUF, 0
    dd HTTP_HDR_BUF_SZ
    dw HC_RX_FAST, 0
    dd HTTP_RX_FAST_SZ
    dw HC_PROMPT_FAST, 0
    dd HTTP_PROMPT_FAST_SZ
    dw HC_TX_FAST, 0
    dd HTTP_TX_FAST_SZ
    dw HC_TOOL_BUF, 0
    dd HTTP_TOOL_BUF_SZ
    dw HC_ACC_CONT_PTR, 0
    dd HTTP_ACCUM_CONTENT_SZ
    dw HC_ACC_REAS_PTR, 0
    dd HTTP_ACCUM_REASON_SZ
    dw HC_ACC_TOOLS_PTR, 0
    dd HTTP_ACCUM_TOOLS_SZ
section .text

.si_sock:
    push    byte HTTP_AF_INET
    pop     rdi
    mov     esi, HTTP_SOCK_STREAM | HTTP_SOCK_NONBLOCK | HTTP_SOCK_CLOEXEC
    xor     edx, edx
    push    byte SYS_socket
    pop     rax
    call    .si_sys
    mov     r15d, eax
    mov     [rbx + HSRV_LISTEN_FD], eax

    mov     edi, r15d
    push    byte HTTP_SOL_SOCKET
    pop     rsi
    push    byte HTTP_SO_REUSEADDR
    pop     rdx
    call    _http_setsockopt_one

    xor     eax, eax
    mov     [rsp + 0], rax
    mov     [rsp + 8], rax
    mov     word [rsp + 0], HTTP_AF_INET
    mov     eax, r13d
    xchg    al, ah
    mov     [rsp + 2], ax
    mov     [rsp + 4], r12d
    mov     edi, r15d
    mov     rsi, rsp
    push    byte 16
    pop     rdx
    push    byte SYS_bind
    pop     rax
    call    .si_sys

    mov     dword [rsp + 64], 16
    mov     edi, r15d
    mov     rsi, rsp
    lea     rdx, [rsp + 64]
    push    byte SYS_getsockname
    pop     rax
    call    .si_sys
    movzx   eax, word [rsp + 2]
    xchg    al, ah
    mov     [rbx + HSRV_BOUND_PORT], ax

    mov     edi, r15d
    mov     esi, 128
    push    byte SYS_listen
    pop     rax
    call    .si_sys

    call    .si_mkefd
    mov     [rbx + HSRV_TOK_EFD], eax
    call    .si_mkefd
    mov     [rbx + HSRV_REQ_EFD], eax

    mov     edi, HTTP_EPOLL_CLOEXEC
    mov     eax, SYS_epoll_create1
    call    .si_sys
    mov     [rbx + HSRV_EPOLL_FD], eax

    mov     edx, [rbx + HSRV_LISTEN_FD]
    mov     r8d, HTTP_EV_LISTEN
    call    .si_epadd
    mov     edx, [rbx + HSRV_TOK_EFD]
    mov     r8d, HTTP_EV_TOKEFD
    call    .si_epadd

    test    dword [rbx + HSRV_FLAGS], HTTP_CFG_INSTALL_SIGNALS
    jz      .si_ok
    and     qword [rel http_sig_stop_flag], 0
    mov     eax, [rbx + HSRV_TOK_EFD]
    mov     [rel http_sig_wake_efd], eax
    mov     dword [rbx + HSRV_SIG_INSTALLED], 1

    xor     eax, eax
    lea     rdi, [rsp + 32]
    mov     ecx, 4
    rep     stosq
    mov     qword [rsp + 32], 1
    mov     edi, HTTP_SIGPIPE
    call    .si_sa
    lea     rax, [rel _http_sig_handler]
    mov     [rsp + 32], rax
    mov     qword [rsp + 40], HTTP_SA_RESTORER
    lea     rax, [rel _http_sig_restorer]
    mov     [rsp + 48], rax
    mov     edi, HTTP_SIGINT
    call    .si_sa
    mov     edi, HTTP_SIGTERM
    call    .si_sa
    jmp     .si_ok

.si_mkefd:
    xor     edi, edi
    mov     esi, HTTP_EFD_NONBLOCK | HTTP_EFD_CLOEXEC
    mov     eax, SYS_eventfd2
.si_sys:
    syscall
    test    rax, rax
    js      .si_sys_err
    ret
.si_sys_err:
    pop     rcx                         ; discard local helper retaddr -> jump to .si_serr!
    jmp     .si_serr
.si_epadd:
    mov     edi, [rbx + HSRV_EPOLL_FD]
    mov     esi, HTTP_EPOLL_CTL_ADD
    mov     ecx, HTTP_EPOLLIN
    call    _http_epoll_ctl
    test    rax, rax
    js      .si_sys_err
    ret
.si_sa:
    lea     rsi, [rsp + 32 + 8]
    xor     edx, edx
    mov     r10d, 8
    push    byte SYS_rt_sigaction
    pop     rax
    syscall
    ret

.si_ok:
    xor     eax, eax
    jmp     .si_ret
.si_serr:
    mov     rdi, rbx
    call    http_server_destroy
    mov     rax, HTTP_ERR_SYSCALL
    jmp     .si_ret
.si_merr:
    mov     rax, HTTP_ERR_MMAP
    jmp     .si_ret
.si_inv:
    mov     rax, HTTP_ERR_INVALID
.si_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void http_server_destroy(HttpServerCtx *srv [rdi])
http_server_destroy:
    test    rdi, rdi
    jz      .sd_dn
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    cmp     qword [rbx + HSRV_CONNS_PTR], 0
    je      .sd_fds
    xor     r12d, r12d
    movzx   r13d, word [rbx + HSRV_MAX_CONNS]
.sd_clp:
    cmp     r12d, r13d
    jae     .sd_fds
    mov     rdi, rbx
    mov     esi, r12d
    call    _http_conn_close
    inc     r12d
    jmp     .sd_clp
.sd_fds:
    cmp     dword [rbx + HSRV_SIG_INSTALLED], 0
    je      .sd_c4
    mov     dword [rel http_sig_wake_efd], -1
.sd_c4:
    xor     r12d, r12d
.sd_flp:
    mov     edi, [rbx + HSRV_LISTEN_FD + r12*4]
    test    edi, edi
    js      .sd_fnx
    push    byte SYS_close
    pop     rax
    syscall
.sd_fnx:
    inc     r12d
    cmp     r12d, 4
    jb      .sd_flp
    mov     rdi, [rbx + HSRV_ARENA_PTR]
    test    rdi, rdi
    jz      .sd_z
    mov     rsi, [rbx + HSRV_ARENA_BYTES]
    mov     eax, SYS_munmap
    syscall
.sd_z:
    mov     rdi, rbx
    call    _http_srv_zero
    pop     r13
    pop     r12
    pop     rbx
.sd_dn:
    ret
_http_srv_zero:
    cld
    xor     eax, eax
    mov     ecx, HSRV_SIZE / 8
    rep     stosq
    dec     rax
    mov     [rdi - HSRV_SIZE + HSRV_LISTEN_FD], rax
    mov     [rdi - HSRV_SIZE + HSRV_TOK_EFD], rax
    ret

; void http_server_set_special_tokens(HttpServerCtx *srv [rdi],
;     u32 think_open [esi], u32 think_close [edx], u32 tool_open [ecx], u32 tool_close [r8d])
http_server_set_special_tokens:
    test    rdi, rdi
    jz      .sstk_dn
    test    esi, esi
    jz      .st1
    mov     [rdi + HSRV_TOK_THINK_OPEN], esi
.st1:
    test    edx, edx
    jz      .st2
    mov     [rdi + HSRV_TOK_THINK_CLOSE], edx
.st2:
    test    ecx, ecx
    jz      .st3
    mov     [rdi + HSRV_TOK_TOOL_OPEN], ecx
.st3:
    test    r8d, r8d
    jz      .sstk_dn
    mov     [rdi + HSRV_TOK_TOOL_CLOSE], r8d
.sstk_dn:
    ret

; void http_server_stop(HttpServerCtx *srv [rdi])
http_server_stop:
    test    rdi, rdi
    jz      .sst_dn
    mov     dword [rdi + HSRV_STOP_FLAG], 1
    sfence
    mov     edi, [rdi + HSRV_TOK_EFD]
    jmp     _http_efd_wake
.sst_dn:
    ret

; int32_t http_server_push_token(HttpServerCtx *srv [rdi], const HttpTokEvent *ev [rsi])
http_server_push_token:
    test    rdi, rdi
    jz      .pt_inv
    test    rsi, rsi
    jz      .pt_inv
    mov     eax, [rdi + HSRV_TOK_HEAD]
    mov     edx, eax
    sub     edx, [rdi + HSRV_TOK_TAIL]
    cmp     edx, HTTP_TOK_RING_CAP
    jae     .pt_full
    push    rdi
    push    rax
    mov     edx, eax
    and     edx, HTTP_TOK_RING_MASK
    shl     rdx, 6
    add     rdx, [rdi + HSRV_TOK_RING_PTR]
    mov     rdi, rdx
    mov     edx, HTOK_SIZE
    call    _http_memcpy
    pop     rax
    pop     rdi
    inc     eax
    sfence
    mov     [rdi + HSRV_TOK_HEAD], eax
    mov     eax, 1
    xchg    [rdi + HSRV_TOK_EFD_ARMED], eax
    test    eax, eax
    jnz     .pt_ok
    mov     edi, [rdi + HSRV_TOK_EFD]
    call    _http_efd_wake
.pt_ok:
    xor     eax, eax
    ret
.pt_full:
    mov     eax, HTTP_ERR_FULL
    ret
.pt_inv:
    mov     eax, HTTP_ERR_INVALID
    ret

; int32_t http_server_pop_request(HttpServerCtx *srv [rdi], HttpParsedReq *out [rsi])
http_server_pop_request:
    test    rdi, rdi
    jz      .pr_inv
    test    rsi, rsi
    jz      .pr_inv
    lfence
    mov     eax, [rdi + HSRV_REQ_TAIL]
    cmp     eax, [rdi + HSRV_REQ_HEAD]
    je      .pr_emp
    push    rdi
    push    rax
    mov     edx, eax
    and     edx, HTTP_REQ_RING_MASK
    imul    rdx, rdx, HREQ_SIZE
    add     rdx, [rdi + HSRV_REQ_RING_PTR]
    mov     rdi, rsi
    mov     rsi, rdx
    mov     edx, HREQ_SIZE
    call    _http_memcpy
    pop     rax
    pop     rdi
    inc     eax
    sfence
    mov     [rdi + HSRV_REQ_TAIL], eax
    mov     eax, 1
    ret
.pr_emp:
    xor     eax, eax
    ret
.pr_inv:
    mov     eax, HTTP_ERR_INVALID
    ret

; int64_t http_server_poll_once(HttpServerCtx *srv [rdi], int32_t timeout_ms [esi])
http_server_poll_once:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 768

    test    rdi, rdi
    jz      .po_inv
    mov     rbx, rdi
    mov     r14d, esi                   ; save timeout_ms across _http_drain_tok_ring!
    call    _http_drain_tok_ring
    cmp     dword [rbx + HSRV_STOP_FLAG], 0
    jne     .po_ei
    cmp     dword [rbx + HSRV_SIG_INSTALLED], 0
    je      .po_ep
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .po_ei
.po_ep:

    mov     edi, [rbx + HSRV_EPOLL_FD]
    mov     rsi, rsp
    mov     edx, 64
    mov     r10d, r14d                  ; real timeout_ms!
    mov     eax, SYS_epoll_wait
    syscall
    cmp     rax, 0
    jl      .po_ec

    mov     r12d, eax
    xor     r13d, r13d
.po_lp:
    cmp     r13d, r12d
    jae     .po_post
    imul    rax, r13, 12
    mov     ebp, [rsp + rax + 0]
    mov     r14d, [rsp + rax + 4]
    mov     rdi, rbx
    mov     esi, r14d
    cmp     r14d, HTTP_EV_LISTEN
    je      .po_acc
    cmp     r14d, HTTP_EV_TOKEFD
    je      .po_tok
    test    ebp, HTTP_EPOLLERR | HTTP_EPOLLHUP
    jnz     .po_cl
    test    ebp, HTTP_EPOLLOUT
    jz      .po_in
    call    _http_conn_ptr
    mov     rdi, rbx
    mov     rsi, rax
    mov     edx, r14d
    call    _http_conn_flush_tx
    test    eax, eax
    jnz     .po_nx
    mov     rdi, rbx
    mov     esi, r14d
.po_in:
    test    ebp, HTTP_EPOLLIN | HTTP_EPOLLRDHUP
    jz      .po_nx
    call    _http_on_conn_readable
    jmp     .po_nx
.po_cl:
    call    _http_conn_close
    jmp     .po_nx
.po_acc:
    call    _http_accept_all
    jmp     .po_nx
.po_tok:
    call    _http_drain_tok_ring
.po_nx:
    inc     r13d
    jmp     .po_lp
.po_post:
    mov     rdi, rbx
    call    _http_check_timeouts
    mov     eax, r12d
    jmp     .po_ret
.po_ec:
    cmp     rax, -HTTP_EINTR
    je      .po_ei
    mov     rax, HTTP_ERR_SYSCALL
    jmp     .po_ret
.po_ei:
    xor     eax, eax
    jmp     .po_ret
.po_inv:
    mov     rax, HTTP_ERR_INVALID
.po_ret:
    add     rsp, 768
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; int64_t http_server_run(HttpServerCtx *srv [rdi])
http_server_run:
    push    rbx
    test    rdi, rdi
    jz      .sr_inv
    mov     rbx, rdi
.sr_lp:
    cmp     dword [rbx + HSRV_STOP_FLAG], 0
    jne     .sr_dn
    cmp     dword [rbx + HSRV_SIG_INSTALLED], 0
    je      .sr_p
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .sr_dn
.sr_p:
    mov     rdi, rbx
    mov     esi, 50
    call    http_server_poll_once
    test    rax, rax
    jns     .sr_lp
    jmp     .sr_ret
.sr_dn:
    xor     eax, eax
    jmp     .sr_ret
.sr_inv:
    mov     rax, HTTP_ERR_INVALID
.sr_ret:
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
section .text

%endif ; HTTP_OPENAI_INC
