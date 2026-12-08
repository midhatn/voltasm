; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; serve_runtime.inc - Pure x86-64 NASM OpenAI HTTP/1.1 + SSE Serving Runtime
;   for Dual-V100 TP=2 Qwen3.8-27B (--serve [host:]port)
;   Included at bottom of engine/qwen38/main.asm after http_openai.inc.
;
; Capabilities:
;   - Supports BOTH V100-FP6-Diamond AND Unsloth GGUF (+ optional --dflash2 & --mmproj)
;   - Dynamic special-token ID wiring from GGUF/HF vocab (<think>, </think>,
;     <tool_call>, </tool_call>, <|im_end|>)
;   - Transparent Qwen3.8 native XML (<function=name><parameter=k>v</parameter></function>)
;     AND JSON ({"name":...,"arguments":...}) <tool_call> -> OpenAI delta.tool_calls!
;   - Multimodal OpenAI image_url support: data:...;base64,... (P6 PPM), file://,
;     local PPM paths, AND optional agentic crop_zoom / roi / bbox [x0,y0,x1,y1]
;   - Hybrid DDR4 Unified Radix Cache (--prefix-cache) integration:
;     * Semantic <|im_end|> checkpointing (enables Turn 2+ multi-turn tool cache hits!)
;     * Prompt-end checkpointing (PFX_SLF_PROMPT_END, exempt from Delta=2048)
;     * Cryptographic Vision SHA-256 namespace salting (0 cross-image collisions)
;     * Layer-wise Overlapped Dual-GPU NVC3B5 Async DMA restore/save
;     * Reports usage.prompt_tokens_details.cached_tokens + cold/warm TTFT logs
;   - True token-by-token SSE streaming flush via ring-buffer mode + clean SIGTERM/SIGINT!
; ============================================================================
%ifndef SERVE_RUNTIME_INC
%define SERVE_RUNTIME_INC

%ifndef PFX_INVALID_ID
%define PFX_INVALID_ID      0xFFFFFFFF
%endif
%ifndef PFX_SLF_SEMANTIC
%define PFX_SLF_SEMANTIC    (1 << 0)
%endif
%ifndef PFX_SLF_PROMPT_END
%define PFX_SLF_PROMPT_END  (1 << 3)
%endif
%ifndef PFX_SLF_COALESCE
%define PFX_SLF_COALESCE    (1 << 6)
%endif
%ifndef PC_WHY_RELEASE
%define PC_WHY_RELEASE      0
%define PC_WHY_EVICT        1
%define PC_WHY_COALESCE     2
%endif
%ifndef COAL_MIN_SHARED
%define COAL_MIN_SHARED     1024
%define COAL_TIMEOUT_NS     30000000000
%define COAL_HELD           1
%define COAL_WAKE_DIRECT    0
%define CTRY_CONN_IDX       0
%define CTRY_CONN_GEN       4
%define CTRY_REQ_ID         8
%define CTRY_TOK_LEN        12
%define CTRY_TOKS_PTR       16
%define CTRY_NS_SALT        24
%define CTRY_HAVE_CACHED    32
%define CTRY_IS_MULTIMODAL  36
%define CTRY_NOW_NS         40
%define CTRY_PAYLOAD_PTR    48
%define CTRY_OUT_TARGET_L   56
%define CTRY_SIZE           64
%define CCTX_HOLD_COUNT     40
%define CCTX_SIZE           15040
%endif
%ifndef SCFG_TEMPERATURE
%define SCFG_TEMPERATURE        0
%define SCFG_TOP_P              4
%define SCFG_TOP_K              8
%define SCFG_PRESENCE_PENALTY   12
%define SCFG_SEED               16
%define SCFG_FLAGS              24
%endif

; External symbols from tokenizer / engine / serve_scale_runtime.inc
extern tok_decode_to_buf
extern gg_im_end, gg_tok_think_open, gg_tok_think_close, gg_tok_tool_open, gg_tok_tool_close
extern g_serve_mode, g_pfx_budget_mib, g_pfx_active, g_gpu_poisoned
extern g_pc_evict_only, g_pc_min_tokens
extern g_pfx_last_restore_ns, g_pfx_last_save_ns, g_pfx_last_cached_toks, g_pfx_last_slot_id
extern q38_pfx_lookup_and_restore, q38_pfx_peek_longest, q38_pfx_save_checkpoint, q38_pfx_save_checkpoint_async
extern q38_pfx_async_fence, q38_async_kv_poll_hook, q38_pr4_shutdown
%ifndef SERVING_SAFETY_INC
extern pc_evict_policy_should_dump, http_format_ctx_over_budget_resp
extern coal_common_prefix_len, coal_init, coal_begin_prefill, coal_advance_prefill
extern coal_push_ready, coal_pop_ready, coal_try_hold, coal_next_ckpt
extern coal_on_ckpt_saved, coal_poll_holds, coal_end_prefill
%endif
extern g_pfx_last_df2_restored, g_df2_ring_synced, g_df2_last_prob_n_comm
extern g_sampling_active, g_sampler_cfg, g_req_rng, g_presence_bitset
extern pr7_rng_seed, pr7_presence_reset, pr7_presence_mark
extern g_vis_inited, g_vis_mem_ptrs, g_vis_mem_lens, g_vis_img_paths, g_vis_n_images
extern q38_vision_clear_request, q38_vision_get_hash_salt, _vis_mmap_ro
extern g_loop_active, g_loop_req_t_override, g_loop_cd_mode
extern q38_loop_reset_seq, q38_loop_reset_seq_empty, q38_loop_feed_tokens
extern q38_loop_clip_prefill_chunk, q38_loop_ensure_compiled_t, q38_loop_on_token

section .rodata
align 16
m_srv_k_loopt: db "loop_t", 0
align 4
srv_f32_neg2:   dd 0xc0000000
srv_f32_pos2:   dd 0x40000000
srv_b64_lut:
    ; 128-byte ASCII -> 6-bit Base64 decode table (0xFF = invalid, 0xFE = '=' / whitespace)
    db 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFE,0xFE,0xFF,0xFF,0xFE,0xFF,0xFF ; 0..15
    db 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF ; 16..31
    db 0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,  62,0xFF,  62,0xFF,  63 ; 32..47 ('+','-'->62,'/'->63)
    db   52,  53,  54,  55,  56,  57,  58,  59,  60,  61,0xFF,0xFF,0xFF,0xFE,0xFF,0xFF ; 48..63 ('0'-'9','=')
    db 0xFF,   0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14 ; 64..79 ('A'-'O')
    db   15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,0xFF,0xFF,0xFF,0xFF,  63 ; 80..95 ('P'-'Z','_'->63)
    db 0xFF,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40 ; 96..111 ('a'-'o')
    db   41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,0xFF,0xFF,0xFF,0xFF,0xFF ; 112..127 ('p'-'z')

m_srv_listen1:  db "[Server] OpenAI HTTP/SSE server listening on http://", 0
m_srv_colon:    db ":", 0
m_srv_listen2:  db " (model=", 0
m_srv_listen3:  db ", prefix_cache=", 0
m_srv_listen4:  db " MiB, vision=", 0
m_srv_listen5:  db ", dflash2=", 0
m_srv_listen6:  db ")", 10, 0
m_srv_init_err: db "[ERR] http_server_init failed (port in use or invalid bind address)", 10, 0
m_srv_req1:     db "[Serve] req=#", 0
m_srv_req2:     db " prompt=", 0
m_srv_req3:     db " cached=", 0
m_srv_req4:     db " gen=", 0
m_srv_req5:     db " ttft=", 0
m_srv_req6:     db " ms (restore=", 0
m_srv_req7:     db " ms, save=", 0
m_srv_req8:     db " ms, vis=", 0
m_srv_req9:     db " ms)", 10, 0
m_srv_bye:      db "[Server] Received shutdown signal -> clean exit (rc=0)", 10, 0
m_srv_pceo1:    db "[PrefixCache] Policy: evict_only=1, min_tokens=", 0
m_srv_pceo2:    db " (skipping release dumps; coalescing checkpoints active)", 10, 0
s_srv_p_msgs:   db "messages", 0
s_srv_p_prompt: db "prompt", 0
s_srv_k_msgs:   db "messages", 0
s_srv_k_cnt:    db "content", 0
s_srv_k_txt:    db "text", 0
s_srv_k_img:    db "image_url", 0
s_srv_k_url:    db "url", 0
s_srv_k_crop:   db "crop_zoom", 0
s_srv_k_roi:    db "roi", 0
s_srv_k_bbox:   db "bbox", 0
s_srv_base64:   db ";base64,", 0
s_srv_file_pfx: db "file://", 0
s_srv_fn_tag:   db "<function=", 0
s_srv_pm_tag:   db "<parameter=", 0
s_srv_pm_end:   db "</parameter>", 0
s_srv_fn_end:   db "</function>", 0
s_srv_j_name:   db '{"name":"', 0
s_srv_j_args:   db '","arguments":{', 0
s_srv_j_end:    db '}}', 0
s_srv_ppm_hdr:  db "P6", 10, 0
s_srv_ppm_255:  db 10, "255", 10, 0

section .bss
alignb 64
cfg_serve_addr:     resq 1
cfg_api_key:        resq 1
cfg_model_id:       resq 1
cfg_prefill_think:  resd 1
cfg_no_think_dfa:   resd 1
cfg_no_tool_dfa:    resd 1
cfg_max_body_mb:    resd 1
srv_bind_ip_be:     resd 1
srv_bind_port:      resd 1
srv_tok_tool_open:  resd 1
srv_tok_tool_close: resd 1
srv_tok_im_end:     resd 1

alignb 64
g_http_srv:         resb HSRV_SIZE
alignb 64
g_http_cfg:         resb HCFG_SIZE
alignb 64
g_http_req:         resb HREQ_SIZE
alignb 64
g_http_ev:          resb HTOK_SIZE

; Per-request decoded multimodal image buffers (mmap'd and freed after each request!)
srv_img_mmaps:      resq 64
srv_img_mlens:      resq 64
srv_img_path_pool:  resb (64 * 512)         ; NUL-terminated local path copies for up to 64 images
srv_img_cnt:        resd 1

; Tool-call XML -> JSON translation buffers (32 KiB raw + 32 KiB JSON)
srv_tc_raw_buf:     resb 32768
srv_tc_raw_len:     resd 1
srv_tc_in_tool:     resd 1
srv_tc_json_buf:    resb 32768
srv_tc_json_len:    resd 1
srv_tok_tmp:        resb 64
srv_cur_prompt_toks: resd 1
srv_cur_cached_toks: resd 1
srv_cur_compl_toks:  resd 1

; Resident idle GPU slot tracker (used only when --pc-evict-only is enabled!)
alignb 64
srv_live_valid:      resd 1
srv_live_len:        resd 1
srv_live_parent:     resd 1
srv_live_df2_synced: resd 1
srv_live_rope_delta: resd 1
srv_live_loop_t:     resd 1
srv_live_is_mm:      resd 1
srv_live_pad0:       resd 1
srv_live_ns_salt:    resq 1
alignb 16
srv_live_toks:       resd 262144

; In-flight prefill coalescing state & typed HTTP 400 response buffer
alignb 64
g_coal_ctx:          resb CCTX_SIZE
alignb 16
srv_coal_tmp_req:    resb HREQ_SIZE
alignb 16
srv_coal_try:        resb CTRY_SIZE
srv_coal_last_poll:  resd 1
srv_coal_active:     resd 1
srv_coal_leader_lt:  resd 1
alignb 16
srv_coal_tmp_toks:   resd 262144
srv_err400_buf:      resb 1536

section .text

; ============================================================================
; 1. Parse --serve [host:]port -> srv_bind_ip_be (network byte order), srv_bind_port (host u16)
;    Accepts: "127.0.0.1:8088", "0.0.0.0:8080", ":8080", "8080", "localhost:8088"
; ============================================================================
srv_parse_host_port:
    push    rbx
    push    r12
    mov     dword [rel srv_bind_ip_be], 0x0100007F ; default 127.0.0.1
    mov     dword [rel srv_bind_port], 8080        ; default 8080
    test    rdi, rdi
    jz      .shp_ok

    ; Scan for ':'
    mov     rsi, rdi
    xor     rbx, rbx                        ; colon_ptr
.shp_sc:
    mov     al, [rsi]
    test    al, al
    jz      .shp_sc_dn
    cmp     al, ':'
    jne     .shp_sc_nx
    mov     rbx, rsi
.shp_sc_nx:
    inc     rsi
    jmp     .shp_sc
.shp_sc_dn:
    test    rbx, rbx
    jnz     .shp_has_colon
    ; Bare port number (e.g. "8088")
    call    parse_u64
    test    rax, rax
    jz      .shp_ok
    cmp     rax, 65535
    ja      .shp_ok
    mov     [rel srv_bind_port], eax
    jmp     .shp_ok

.shp_has_colon:
    ; Parse port after ':'
    lea     rdi, [rbx + 1]
    push    rsi
    call    parse_u64
    pop     rsi
    test    rax, rax
    jz      .shp_ip
    cmp     rax, 65535
    ja      .shp_ip
    mov     [rel srv_bind_port], eax
.shp_ip:
    mov     rdi, [rel cfg_serve_addr]
    cmp     rdi, rbx
    je      .shp_any                        ; ":8080" -> 0.0.0.0
    ; Check "0.0.0.0" or "*"
    cmp     byte [rdi], '*'
    je      .shp_any
    ; Parse dotted IPv4 a.b.c.d into 4 bytes (little-endian u32 == network byte order!)
    xor     r12d, r12d                      ; packed ip
    xor     ecx, ecx                        ; octet idx 0..3
    mov     rsi, rdi
.shp_oct:
    cmp     ecx, 4
    jae     .shp_ip_done
    xor     edx, edx                        ; val
    xor     r8d, r8d                        ; digit cnt
.shp_dig:
    cmp     rsi, rbx
    jae     .shp_oct_end
    movzx   eax, byte [rsi]
    cmp     al, '.'
    je      .shp_oct_dot
    sub     al, '0'
    cmp     al, 9
    ja      .shp_keep_lo                    ; e.g. "localhost" -> keep 127.0.0.1
    imul    edx, edx, 10
    add     edx, eax
    inc     r8d
    inc     rsi
    jmp     .shp_dig
.shp_oct_dot:
    inc     rsi
.shp_oct_end:
    test    r8d, r8d
    jz      .shp_keep_lo
    cmp     edx, 255
    ja      .shp_keep_lo
    mov     eax, ecx
    shl     eax, 3
    push    rcx
    mov     cl, al
    shl     edx, cl
    pop     rcx
    or      r12d, edx
    inc     ecx
    jmp     .shp_oct
.shp_ip_done:
    mov     [rel srv_bind_ip_be], r12d
    jmp     .shp_ok
.shp_any:
    mov     dword [rel srv_bind_ip_be], 0
.shp_keep_lo:
.shp_ok:
    pop     r12
    pop     rbx
    ret

; Print IPv4 in network byte order (edi) as a.b.c.d
srv_print_ipv4:
    push    rbx
    mov     ebx, edi
    movzx   edi, bl
    call    sys_print_u64
    mov     edi, '.'
    call    .sp_ch
    mov     eax, ebx
    shr     eax, 8
    movzx   edi, al
    call    sys_print_u64
    mov     edi, '.'
    call    .sp_ch
    mov     eax, ebx
    shr     eax, 16
    movzx   edi, al
    call    sys_print_u64
    mov     edi, '.'
    call    .sp_ch
    mov     eax, ebx
    shr     eax, 24
    movzx   edi, al
    call    sys_print_u64
    pop     rbx
    ret
.sp_ch:
    sub     rsp, 16
    mov     [rsp], dil
    mov     byte [rsp + 1], 0
    mov     rdi, rsp
    call    sys_write_str
    add     rsp, 16
    ret

; ============================================================================
; 2. Multimodal image_url Extractor (Base64 PPM + file:// + local path + crop_zoom ROI)
; ============================================================================

; Internal: srv_find_sub(rdi = hay, rsi = hay_end, rdx = needle_cstr) -> rax = match ptr or 0
srv_find_sub:
    push    rbx
    push    r12
    mov     r12, rdi
    mov     rdi, rdx
    call    str_len
    mov     rbx, rax                        ; nlen
    test    rbx, rbx
    jz      .sfs_no
.sfs_lp:
    lea     rax, [r12 + rbx]
    cmp     rax, rsi
    ja      .sfs_no
    xor     ecx, ecx
.sfs_cmp:
    cmp     rcx, rbx
    jae     .sfs_hit
    mov     al, [r12 + rcx]
    cmp     al, [rdx + rcx]
    jne     .sfs_nx
    inc     rcx
    jmp     .sfs_cmp
.sfs_nx:
    inc     r12
    jmp     .sfs_lp
.sfs_hit:
    mov     rax, r12
    pop     r12
    pop     rbx
    ret
.sfs_no:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; Internal: srv_b64_decode(rdi = src, rsi = src_len, rdx = dst, rcx = dst_cap) -> rax = out_len
srv_b64_decode:
    push    rbx
    push    r12
    push    r13
    xor     r8, r8                          ; out_len
    xor     r9d, r9d                        ; bit_acc
    xor     r10d, r10d                      ; bit_cnt
    lea     r11, [rel srv_b64_lut]
    xor     r12, r12                        ; i = 0
.b64_lp:
    cmp     r12, rsi
    jae     .b64_dn
    movzx   eax, byte [rdi + r12]
    inc     r12
    cmp     al, '='
    je      .b64_dn
    cmp     al, '\'                         ; skip JSON escape '\' before '/' in "\/"!
    je      .b64_lp
    cmp     al, 128
    jae     .b64_lp
    movzx   ebx, byte [r11 + rax]
    cmp     bl, 0xFE
    jae     .b64_lp                         ; skip whitespace / invalid
    shl     r9d, 6
    or      r9d, ebx
    add     r10d, 6
    cmp     r10d, 8
    jb      .b64_lp
    sub     r10d, 8
    cmp     r8, rcx
    jae     .b64_dn
    mov     eax, r9d
    push    rcx
    mov     cl, r10b
    shr     eax, cl
    pop     rcx
    mov     [rdx + r8], al
    inc     r8
    jmp     .b64_lp
.b64_dn:
    mov     rax, r8
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: srv_free_req_imgs() - Release mmap'd base64/cropped image buffers & clear vision slots
srv_free_req_imgs:
    push    rbx
    push    r12
    call    q38_vision_clear_request
    xor     ebx, ebx
.sfi_lp:
    cmp     ebx, 64
    jae     .sfi_dn
    lea     rax, [rel srv_img_mmaps]
    mov     rdi, [rax + rbx*8]
    test    rdi, rdi
    jz      .sfi_nx
    lea     rcx, [rel srv_img_mlens]
    mov     rsi, [rcx + rbx*8]
    mov     qword [rax + rbx*8], 0
    mov     qword [rcx + rbx*8], 0
    call    sys_munmap
.sfi_nx:
    inc     ebx
    jmp     .sfi_lp
.sfi_dn:
    mov     dword [rel srv_img_cnt], 0
    pop     r12
    pop     rbx
    ret

; Internal: srv_crop_ppm_mem(rdi = ppm_ptr, rsi = ppm_len, rdx = &bbox_i32[4] {x0,y0,x1,y1})
;   -> rax = new_mmap_ptr (or 0 on fail), rdx = new_ppm_len, rcx = new_mmap_cap
;   Crops P6 PPM RGB24 image to [x0..x1, y0..y1] (auto-detects normalized 0..1000 vs pixel coords)!
srv_crop_ppm_mem:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (80 B): [0]=ppm_ptr, [8]=ppm_len, [16]=bbox_ptr, [24]=w, [28]=h, [32]=rgb_ptr,
    ;               [40]=cx0, [44]=cy0, [48]=cw, [52]=ch, [56]=out_ptr, [64]=out_cap
    sub     rsp, 80
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx

    ; Quick P6 header parse: "P6" ws W ws H ws 255 <1 ws byte> <RGB24>
    cmp     rsi, 12
    jb      .scp_fail
    cmp     word [rdi], 0x3650              ; "P6"
    jne     .scp_fail
    lea     r12, [rdi + 2]
    lea     r13, [rdi + rsi]
    call    .scp_u32
    test    eax, eax
    jle     .scp_fail
    cmp     eax, 32768
    ja      .scp_fail
    mov     [rsp + 24], eax                 ; w
    call    .scp_u32
    test    eax, eax
    jle     .scp_fail
    cmp     eax, 32768
    ja      .scp_fail
    mov     [rsp + 28], eax                 ; h
    call    .scp_u32                        ; maxval (255)
    cmp     eax, 255
    jne     .scp_fail
    cmp     r12, r13
    jae     .scp_fail
    inc     r12                             ; single whitespace delimiter after 255
    mov     [rsp + 32], r12                 ; rgb_ptr

    ; Bounds-check RGB24 payload length strictly against ppm_end (prevents SIGBUS/SIGSEGV on truncated PPM!)
    mov     eax, [rsp + 24]
    mov     ecx, [rsp + 28]
    imul    rax, rcx
    imul    rax, 3                          ; need_bytes = (u64)w * h * 3
    mov     rcx, r13
    sub     rcx, r12                        ; avail_bytes = ppm_end - rgb_ptr
    cmp     rcx, rax
    jb      .scp_fail

    ; Compute pixel bbox clamped to [0..w], [0..h]
    mov     rbx, [rsp + 16]
    mov     eax, [rbx + 0]                  ; x0
    mov     ecx, [rbx + 4]                  ; y0
    mov     r8d, [rbx + 8]                  ; x1
    mov     r9d, [rbx + 12]                 ; y1
    mov     r10d, [rsp + 24]                ; w
    mov     r11d, [rsp + 28]                ; h
    ; Clamp 0 <= x0 < w, 0 <= y0 < h, x0 < x1 <= w, y0 < y1 <= h
    cmp     eax, 0
    jge     .scp_x0_ok
    xor     eax, eax
.scp_x0_ok:
    cmp     ecx, 0
    jge     .scp_y0_ok
    xor     ecx, ecx
.scp_y0_ok:
    cmp     eax, r10d
    jge     .scp_fail
    cmp     ecx, r11d
    jge     .scp_fail
    cmp     r8d, r10d
    jle     .scp_x1_ok
    mov     r8d, r10d
.scp_x1_ok:
    cmp     r9d, r11d
    jle     .scp_y1_ok
    mov     r9d, r11d
.scp_y1_ok:
    sub     r8d, eax                        ; cw
    sub     r9d, ecx                        ; ch
    cmp     r8d, 16
    jl      .scp_fail
    cmp     r9d, 16
    jl      .scp_fail
    mov     [rsp + 40], eax
    mov     [rsp + 44], ecx
    mov     [rsp + 48], r8d
    mov     [rsp + 52], r9d

    ; Allocate output PPM buffer: 64 + cw * ch * 3
    mov     rax, r8
    imul    rax, r9
    imul    rax, 3
    add     rax, 4096
    and     rax, ~4095
    mov     [rsp + 64], rax
    mov     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .scp_fail
    mov     [rsp + 56], rax

    ; Write P6 header: "P6\n<cw> <ch>\n255\n"
    mov     rdi, rax
    mov     byte [rdi + 0], 'P'
    mov     byte [rdi + 1], '6'
    mov     byte [rdi + 2], 10
    add     rdi, 3
    mov     esi, [rsp + 48]
    call    .scp_put_u32
    mov     byte [rdi], ' '
    inc     rdi
    mov     esi, [rsp + 52]
    call    .scp_put_u32
    mov     byte [rdi + 0], 10
    mov     byte [rdi + 1], '2'
    mov     byte [rdi + 2], '5'
    mov     byte [rdi + 3], '5'
    mov     byte [rdi + 4], 10
    add     rdi, 5                          ; dst RGB cursor

    ; Copy ch rows of cw*3 bytes
    mov     r14d, [rsp + 44]                ; y = cy0
    mov     r15d, [rsp + 52]                ; rows left
    mov     ebp, [rsp + 48]
    imul    ebp, 3                          ; row_bytes
    mov     ebx, [rsp + 24]
    imul    ebx, 3                          ; src_stride
    mov     r10d, [rsp + 40]
    imul    r10d, 3                         ; x0 * 3
.scp_row:
    test    r15d, r15d
    jle     .scp_done
    mov     rax, r14
    imul    rax, rbx
    add     rax, r10
    mov     rsi, [rsp + 32]
    add     rsi, rax
    cld
    mov     ecx, ebp
    rep     movsb
    inc     r14d
    dec     r15d
    jmp     .scp_row

.scp_done:
    mov     rax, [rsp + 56]
    mov     rdx, rdi
    sub     rdx, rax                        ; exact new_ppm_len
    mov     rcx, [rsp + 64]                 ; new_mmap_cap
    jmp     .scp_ret
.scp_fail:
    xor     eax, eax
    xor     edx, edx
    xor     ecx, ecx
.scp_ret:
    add     rsp, 80
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.scp_u32:
    ; skip whitespace & '#' comments at r12..r13, parse u32 -> eax
.su_ws:
    cmp     r12, r13
    jae     .su_err
    movzx   eax, byte [r12]
    cmp     al, '#'
    je      .su_cmt
    cmp     al, ' '
    je      .su_sk
    cmp     al, 9
    je      .su_sk
    cmp     al, 10
    je      .su_sk
    cmp     al, 13
    je      .su_sk
    jmp     .su_num
.su_cmt:
    inc     r12
    cmp     r12, r13
    jae     .su_err
    cmp     byte [r12], 10
    jne     .su_cmt
.su_sk:
    inc     r12
    jmp     .su_ws
.su_num:
    xor     eax, eax
    xor     ecx, ecx
.su_d:
    cmp     r12, r13
    jae     .su_dn
    movzx   edx, byte [r12]
    sub     edx, '0'
    cmp     edx, 9
    ja      .su_dn
    imul    eax, eax, 10
    add     eax, edx
    inc     r12
    inc     ecx
    jmp     .su_d
.su_dn:
    test    ecx, ecx
    jz      .su_err
    ret
.su_err:
    mov     eax, -1
    ret
.scp_put_u32:
    ; format esi (u32) at [rdi], advancing rdi
    sub     rsp, 24
    mov     eax, esi
    xor     ecx, ecx
.sp_d:
    xor     edx, edx
    mov     r8d, 10
    div     r8d
    add     dl, '0'
    mov     [rsp + rcx], dl
    inc     ecx
    test    eax, eax
    jnz     .sp_d
.sp_o:
    dec     ecx
    mov     al, [rsp + rcx]
    mov     [rdi], al
    inc     rdi
    test    ecx, ecx
    jnz     .sp_o
    add     rsp, 24
    ret

; Internal: srv_jp_find_key_cstr(obj_s [rdi], end [rsi], key_cstr [rdx],
;                                out_vs [rcx], out_ve [r8]) -> rax (ptr after '}', or 0 on bad JSON)
; Strict RFC-8259 object key lookup reusing http_openai.inc's _jp_next_kv / _http_streq_cstr!
srv_jp_find_key_cstr:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64                         ; [0..55]=kv_buf (6 pushes+ret=56, +64=120 -> wait align!)
    ; Note: 6 pushes (48B) + ret (8B) = 56B; sub rsp, 72 -> 128B (16B ABI aligned!)
    sub     rsp, 8
    and     qword [rcx], 0
    test    r8, r8
    jz      .sfk_nv
    and     qword [r8], 0
.sfk_nv:
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    mov     r13, rcx
    mov     r14, r8
    cmp     rbx, rbp
    jae     .sfk_bad
    cmp     byte [rbx], '{'
    jne     .sfk_bad
    lea     rdi, [rbx + 1]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rbx, rax
    cmp     rbx, rbp
    jae     .sfk_bad
    cmp     byte [rbx], '}'
    je      .sfk_ok
.sfk_lp:
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, rsp
    call    _jp_next_kv
    test    rax, rax
    jz      .sfk_bad
    mov     rbx, rax
    mov     rdi, rsp
    mov     rsi, [rsp + 32]
    mov     rdx, r12
    call    _http_streq_cstr
    test    eax, eax
    jz      .sfk_nx
    mov     rax, [rsp + 40]
    mov     [r13], rax
    test    r14, r14
    jz      .sfk_nx
    mov     rax, [rsp + 48]
    mov     [r14], rax
.sfk_nx:
    mov     rdi, rbx
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .sfk_end
    mov     rbx, rax
    jmp     .sfk_lp
.sfk_end:
    cmp     rbx, rbp
    jae     .sfk_bad
    cmp     byte [rbx], '}'
    jne     .sfk_bad
.sfk_ok:
    lea     rax, [rbx + 1]
    jmp     .sfk_ret
.sfk_bad:
    xor     eax, eax
.sfk_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: srv_parse_bbox_arr(arr_s [rdi], arr_e [rsi], out_i32_4 [rdx]) -> eax (1 ok, 0 fail)
; Parses JSON array of 4 signed integers [x0, y0, x1, y1] (clamped to i32).
srv_parse_bbox_arr:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                         ; [0]=tmp_i64 (5 pushes+ret=48, +16=64 -> 16B aligned!)
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    cmp     rbx, rbp
    jae     .sba_bad
    cmp     byte [rbx], '['
    jne     .sba_bad
    inc     rbx
    xor     r13d, r13d                      ; idx 0..3
.sba_lp:
    cmp     r13d, 4
    jae     .sba_ok
    mov     rdi, rbx
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rbx, rax
    mov     rdi, rbx
    mov     rsi, rbp
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .sba_bad
    mov     r14, rax                        ; val_end
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, rsp
    call    _jp_parse_i64
    test    eax, eax
    jz      .sba_bad
    mov     rax, [rsp]
    cmp     rax, -1000000
    jge     .sba_lo_ok
    mov     rax, -1000000
.sba_lo_ok:
    cmp     rax, 1000000
    jle     .sba_hi_ok
    mov     rax, 1000000
.sba_hi_ok:
    mov     [r12 + r13*4], eax
    inc     r13d
    mov     rbx, r14
    cmp     r13d, 4
    jae     .sba_ok
    mov     rdi, rbx
    mov     rsi, rbp
    call    _jp_step_comma
    test    rax, rax
    jz      .sba_bad
    mov     rbx, rax
    jmp     .sba_lp
.sba_ok:
    mov     eax, 1
    jmp     .sba_ret
.sba_bad:
    xor     eax, eax
.sba_ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Public: srv_extract_images_from_body(rdi = raw_body, rsi = body_len) -> eax = n_images (>=0) or <0 err
; Strictly walks JSON root -> messages[] -> content[] -> image_url (1:1 with http_openai.inc!),
; never false-matching "image_url" in tools schemas, extra_body, or assistant tool_calls!
srv_extract_images_from_body:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (136 B -> 6 pushes+ret=56, +136=192 = 16B aligned!):
    ;   [0]=msg_cur, [8]=msgs_end, [16]=part_cur, [24]=cnt_end, [32..47]=bbox[4], [48]=has_bbox,
    ;   [56]=tmp_mmap_ptr, [64]=tmp_mmap_len, [72]=url_s, [80]=url_e, [88]=img_s, [96]=img_e,
    ;   [104]=tmp_vs, [112]=tmp_ve, [120]=part_after
    sub     rsp, 136

    mov     r12, rdi                        ; preserve raw_body across srv_free_req_imgs!
    mov     r13, rsi                        ; preserve body_len across srv_free_req_imgs!
    call    srv_free_req_imgs
    test    r12, r12
    jz      .sei_zero
    test    r13, r13
    jz      .sei_zero

    lea     rbp, [r12 + r13]                ; body_end
    mov     rdi, r12
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rdi, rax
    mov     rsi, rbp
    lea     rdx, [rel s_srv_k_msgs]         ; "messages"
    lea     rcx, [rsp + 0]                  ; &msgs_s
    lea     r8,  [rsp + 8]                  ; &msgs_e
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sei_zero
    mov     rax, [rsp + 0]
    test    rax, rax
    jz      .sei_zero
    cmp     byte [rax], '['
    jne     .sei_zero
    inc     rax                             ; after '[' of messages[]
    mov     [rsp + 0], rax
    xor     r15d, r15d                      ; img_idx = 0

.sei_msg_lp:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    call    _jp_skip_ws
    mov     [rsp + 0], rax
    cmp     rax, [rsp + 8]
    jae     .sei_done
    cmp     byte [rax], ']'
    je      .sei_done
    cmp     byte [rax], '{'
    jne     .sei_msg_skip

    ; Inspect message's "content" field
    mov     rdi, rax
    mov     rsi, [rsp + 8]
    lea     rdx, [rel s_srv_k_cnt]          ; "content"
    lea     rcx, [rsp + 16]                 ; &cnt_s
    lea     r8,  [rsp + 24]                 ; &cnt_e
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sei_done
    mov     [rsp + 0], rax                  ; msg_after
    mov     rax, [rsp + 16]
    test    rax, rax
    jz      .sei_msg_nx
    cmp     byte [rax], '['                 ; only array content can hold image_url objects!
    jne     .sei_msg_nx
    inc     rax
    mov     [rsp + 16], rax                 ; part_cur

.sei_part_lp:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    call    _jp_skip_ws
    mov     [rsp + 16], rax
    cmp     rax, [rsp + 24]
    jae     .sei_msg_nx
    cmp     byte [rax], ']'
    je      .sei_msg_nx
    cmp     byte [rax], '{'
    jne     .sei_part_skip

    ; Match http_openai.inc _http_append_content_val precedence: if "text" string exists, skip!
    mov     rdi, rax
    mov     rsi, [rsp + 24]
    lea     rdx, [rel s_srv_k_txt]          ; "text"
    lea     rcx, [rsp + 104]                ; &txt_s
    xor     r8d, r8d
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sei_msg_nx
    mov     [rsp + 120], rax                ; part_after
    mov     rax, [rsp + 104]
    test    rax, rax
    jz      .sei_chk_img
    cmp     byte [rax], '"'
    je      .sei_part_adv

.sei_chk_img:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    lea     rdx, [rel s_srv_k_img]          ; "image_url"
    lea     rcx, [rsp + 88]                 ; &img_s
    lea     r8,  [rsp + 96]                 ; &img_e
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sei_part_adv
    mov     r12, [rsp + 88]                 ; img_s
    mov     rbx, [rsp + 96]                 ; img_e
    test    r12, r12
    jz      .sei_part_adv
    cmp     r15d, 64
    jae     .sei_done

    mov     dword [rsp + 48], 0             ; has_bbox = 0
    cmp     byte [r12], '"'
    je      .sei_str_url
    cmp     byte [r12], '{'
    jne     .sei_err                        ; invalid non-string/non-object image_url (e.g. null/num)

    ; Optional crop_zoom / roi / bbox [x0, y0, x1, y1] strictly inside this image_url object
    mov     rdi, r12
    mov     rsi, rbx
    lea     rdx, [rel s_srv_k_crop]
    lea     rcx, [rsp + 104]
    lea     r8,  [rsp + 112]
    call    srv_jp_find_key_cstr
    cmp     qword [rsp + 104], 0
    jne     .sei_parse_bb
    mov     rdi, r12
    mov     rsi, rbx
    lea     rdx, [rel s_srv_k_roi]
    lea     rcx, [rsp + 104]
    lea     r8,  [rsp + 112]
    call    srv_jp_find_key_cstr
    cmp     qword [rsp + 104], 0
    jne     .sei_parse_bb
    mov     rdi, r12
    mov     rsi, rbx
    lea     rdx, [rel s_srv_k_bbox]
    lea     rcx, [rsp + 104]
    lea     r8,  [rsp + 112]
    call    srv_jp_find_key_cstr
    cmp     qword [rsp + 104], 0
    je      .sei_find_url
.sei_parse_bb:
    mov     rdi, [rsp + 104]
    mov     rsi, [rsp + 112]
    lea     rdx, [rsp + 32]
    call    srv_parse_bbox_arr
    test    eax, eax
    jz      .sei_err
    mov     dword [rsp + 48], 1

.sei_find_url:
    mov     rdi, r12
    mov     rsi, rbx
    lea     rdx, [rel s_srv_k_url]          ; "url"
    lea     rcx, [rsp + 104]
    lea     r8,  [rsp + 112]
    call    srv_jp_find_key_cstr
    mov     r12, [rsp + 104]
    mov     rbx, [rsp + 112]
    test    r12, r12
    jz      .sei_err
    cmp     byte [r12], '"'
    jne     .sei_err

.sei_str_url:
    ; [r12 .. rbx) is a non-empty JSON string literal `"..."`
    mov     rax, rbx
    sub     rax, r12
    cmp     rax, 3
    jb      .sei_err
    inc     r12
    dec     rbx
    mov     [rsp + 72], r12                 ; url_s
    mov     [rsp + 80], rbx                 ; url_e

.sei_proc_url:
    ; Check if data:...;base64,PAYLOAD
    mov     rdi, [rsp + 72]
    mov     rsi, [rsp + 80]
    lea     rdx, [rel s_srv_base64]         ; ";base64,"
    call    srv_find_sub
    test    rax, rax
    jz      .sei_local_path

    ; Base64 decode into mmap'd buffer
    lea     r12, [rax + 8]                  ; b64 payload start
    mov     r13, [rsp + 80]
    sub     r13, r12                        ; b64_len
    mov     rax, r13
    shr     rax, 2
    imul    rax, 3
    add     rax, 4096
    and     rax, ~4095
    mov     r14, rax                        ; mmap_cap
    mov     rdi, r14
    call    sys_mmap_anon
    test    rax, rax
    js      .sei_err
    mov     rbp, rax                        ; raw_ptr

    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbp
    mov     rcx, r14
    call    srv_b64_decode                  ; rax = decoded_len
    test    rax, rax
    jz      .sei_b64_fail

    ; Optional crop_zoom ROI?
    cmp     dword [rsp + 48], 0
    je      .sei_reg_mem
    push    rax                             ; save orig_len
    sub     rsp, 8                          ; keep 16B alignment
    mov     rdi, rbp
    mov     rsi, rax
    lea     rdx, [rsp + 16 + 32]            ; &bbox[4]
    call    srv_crop_ppm_mem                ; rax=new_ptr, rdx=new_len, rcx=new_cap
    add     rsp, 8
    pop     r8
    test    rax, rax
    jz      .sei_b64_fail
    ; Free uncropped buffer, replace with cropped!
    push    rax
    push    rdx
    push    rcx
    sub     rsp, 8
    mov     rdi, rbp
    mov     rsi, r14
    call    sys_munmap
    add     rsp, 8
    pop     r14                             ; new_cap
    pop     rax                             ; new_len
    pop     rbp                             ; new_ptr

.sei_reg_mem:
    lea     rcx, [rel srv_img_mmaps]
    mov     [rcx + r15*8], rbp
    lea     rcx, [rel srv_img_mlens]
    mov     [rcx + r15*8], r14
    lea     rcx, [rel g_vis_mem_ptrs]
    mov     [rcx + r15*8], rbp
    lea     rcx, [rel g_vis_mem_lens]
    mov     [rcx + r15*8], rax
    inc     r15d
    jmp     .sei_part_adv

.sei_b64_fail:
    mov     rdi, rbp
    mov     rsi, r14
    call    sys_munmap
    jmp     .sei_err

.sei_local_path:
    ; Strip optional "file://" prefix and copy NUL-terminated path into srv_img_path_pool[r15]
    mov     rsi, [rsp + 72]
    mov     rbp, [rsp + 80]
    lea     rax, [rsi + 7]
    cmp     rax, rbp
    ja      .sei_cp_path
    cmp     dword [rsi], 0x656c6966         ; "file"
    jne     .sei_cp_path
    cmp     word [rsi + 4], 0x2f3a          ; ":/"
    jne     .sei_cp_path
    cmp     byte [rsi + 6], '/'
    jne     .sei_cp_path
    add     rsi, 7
.sei_cp_path:
    mov     rax, r15
    shl     rax, 9                          ; * 512
    lea     rdi, [rel srv_img_path_pool]
    add     rdi, rax
    push    rdi
    xor     ecx, ecx
.sei_cplp:
    cmp     rsi, rbp
    jae     .sei_cpdn
    cmp     ecx, 510
    jae     .sei_cpdn
    mov     al, [rsi]
    inc     rsi
    cmp     al, '\'
    jne     .sei_cpst
    cmp     rsi, rbp
    jae     .sei_cpdn
    mov     al, [rsi]
    inc     rsi
.sei_cpst:
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .sei_cplp
.sei_cpdn:
    mov     byte [rdi + rcx], 0
    pop     rdi
    cmp     dword [rsp + 48], 0
    jne     .sei_crop_local
    lea     rcx, [rel g_vis_img_paths]
    mov     [rcx + r15*8], rdi
    lea     rcx, [rel g_vis_mem_ptrs]
    mov     qword [rcx + r15*8], 0
    inc     r15d
    jmp     .sei_part_adv

.sei_crop_local:
    ; Apply crop_zoom ROI to local PPM file -> cropped in-memory PPM buffer!
    lea     rsi, [rsp + 56]                 ; &tmp_ptr
    lea     rdx, [rsp + 64]                 ; &tmp_len
    call    _vis_mmap_ro
    test    eax, eax
    jnz     .sei_err
    mov     rdi, [rsp + 56]
    mov     rsi, [rsp + 64]
    lea     rdx, [rsp + 32]                 ; &bbox[4]
    call    srv_crop_ppm_mem                ; rax=new_ptr, rdx=new_len, rcx=new_cap
    push    rax
    push    rdx
    push    rcx
    sub     rsp, 8
    mov     rdi, [rsp + 32 + 56]
    mov     rsi, [rsp + 32 + 64]
    call    sys_munmap
    add     rsp, 8
    pop     r14                             ; new_cap
    pop     rax                             ; new_len
    pop     rbp                             ; new_ptr
    test    rbp, rbp
    jz      .sei_err
    jmp     .sei_reg_mem

.sei_part_skip:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .sei_msg_nx
    mov     [rsp + 120], rax
.sei_part_adv:
    mov     rdi, [rsp + 120]
    mov     rsi, [rsp + 24]
    call    _jp_step_comma
    test    rax, rax
    jz      .sei_msg_nx
    mov     [rsp + 16], rax
    jmp     .sei_part_lp

.sei_msg_skip:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .sei_done
    mov     [rsp + 0], rax
.sei_msg_nx:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    call    _jp_step_comma
    test    rax, rax
    jz      .sei_done
    mov     [rsp + 0], rax
    jmp     .sei_msg_lp

.sei_done:
    mov     [rel g_vis_n_images], r15d
    mov     [rel srv_img_cnt], r15d
    mov     eax, r15d
    jmp     .sei_ret
.sei_zero:
    xor     eax, eax
    jmp     .sei_ret
.sei_err:
    call    srv_free_req_imgs
    mov     eax, -1
.sei_ret:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 3. Qwen3.8 XML (<function=name><parameter=k>v</parameter></function>)
;    to OpenAI JSON ({"name":"...","arguments":{...}}) Translator!
;    Input: srv_tc_raw_buf[0..srv_tc_raw_len].
;    Output: rax = ptr to JSON payload (either srv_tc_json_buf if XML translated,
;            or srv_tc_raw_buf unchanged if already JSON!), edx = byte len!
; ============================================================================
srv_translate_tool_call:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; [0]=first_param (6 pushes+ret=56, +40=96 -> 16B aligned!)

    lea     r12, [rel srv_tc_raw_buf]
    mov     r13d, [rel srv_tc_raw_len]
    lea     r13, [r12 + r13]                ; raw_end

    ; Skip leading whitespace
.stc_ws:
    cmp     r12, r13
    jae     .stc_passthrough
    movzx   eax, byte [r12]
    cmp     al, ' '
    je      .stc_ws_a
    cmp     al, 9
    je      .stc_ws_a
    cmp     al, 10
    je      .stc_ws_a
    cmp     al, 13
    je      .stc_ws_a
    jmp     .stc_chk_xml
.stc_ws_a:
    inc     r12
    jmp     .stc_ws

.stc_chk_xml:
    ; Check if starts with "<function=" (10 bytes)
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel s_srv_fn_tag]
    call    srv_find_sub
    cmp     rax, r12
    jne     .stc_passthrough

    ; Extract function name from [r12+10 .. '>']
    lea     rbx, [r12 + 10]
    mov     rbp, rbx
.stc_fn_gt:
    cmp     rbp, r13
    jae     .stc_passthrough
    cmp     byte [rbp], '>'
    je      .stc_fn_ok
    inc     rbp
    jmp     .stc_fn_gt
.stc_fn_ok:
    ; Write '{"name":"' + escaped(fn_name) + '","arguments":{' into srv_tc_json_buf
    lea     r14, [rel srv_tc_json_buf]      ; out cursor
    lea     r15, [r14 + 32000]              ; safe cap
    lea     rsi, [rel s_srv_j_name]
    call    .stc_put_cstr
    mov     rsi, rbx
    mov     rdx, rbp
    sub     rdx, rbx
    call    .stc_put_jesc
    lea     rsi, [rel s_srv_j_args]
    call    .stc_put_cstr

    lea     r12, [rbp + 1]                  ; after '>'
    mov     dword [rsp + 0], 1              ; first_param = 1

    ; Loop over all <parameter=KEY>VAL</parameter> pairs
.stc_pm_lp:
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel s_srv_pm_tag]         ; "<parameter=" (11 B)
    call    srv_find_sub
    test    rax, rax
    jz      .stc_pm_done
    lea     rbx, [rax + 11]                 ; key_start
    mov     rbp, rbx
.stc_pk_gt:
    cmp     rbp, r13
    jae     .stc_pm_done
    cmp     byte [rbp], '>'
    je      .stc_pk_ok
    inc     rbp
    jmp     .stc_pk_gt
.stc_pk_ok:
    lea     r8, [rbp + 1]                   ; val_start
    push    rbx
    push    rbp
    push    r8
    mov     rdi, r8
    mov     rsi, r13
    lea     rdx, [rel s_srv_pm_end]         ; "</parameter>" (12 B)
    call    srv_find_sub
    pop     r8
    pop     rbp
    pop     rbx
    test    rax, rax
    jz      .stc_pm_done
    mov     r9, rax                         ; val_end
    lea     r12, [rax + 12]                 ; advance past </parameter>

    ; Trim single leading '\n' and single trailing '\n' from parameter value (Qwen3.8 XML format!)
    cmp     r8, r9
    jae     .stc_tr_ok
    cmp     byte [r8], 10
    jne     .stc_tr_t
    inc     r8
.stc_tr_t:
    cmp     r8, r9
    jae     .stc_tr_ok
    cmp     byte [r9 - 1], 10
    jne     .stc_tr_ok
    dec     r9
.stc_tr_ok:
    ; Emit ',' if not first param (bounds-checked against r15!)
    cmp     dword [rsp + 0], 0
    jne     .stc_no_com
    mov     al, ','
    call    .stc_put_ch
.stc_no_com:
    mov     dword [rsp + 0], 0
    ; Emit "KEY":
    mov     al, '"'
    call    .stc_put_ch
    mov     rsi, rbx
    mov     rdx, rbp
    sub     rdx, rbx
    call    .stc_put_jesc
    mov     al, '"'
    call    .stc_put_ch
    mov     al, ':'
    call    .stc_put_ch

    ; Strictly validate RFC-8259 JSON object/array/bool/null/number before emitting raw; else quote as string!
    mov     rdx, r9
    sub     rdx, r8
    test    rdx, rdx
    jz      .stc_val_str
    movzx   eax, byte [r8]
    cmp     al, '{'
    je      .stc_chk_json_val
    cmp     al, '['
    je      .stc_chk_json_val
    cmp     al, 't'
    je      .stc_chk_true
    cmp     al, 'f'
    je      .stc_chk_false
    cmp     al, 'n'
    je      .stc_chk_null
    cmp     al, '-'
    je      .stc_chk_num
    sub     al, '0'
    cmp     al, 9
    jbe     .stc_chk_num
    jmp     .stc_val_str
.stc_chk_json_val:
    ; Only emit raw object/array if _jp_skip_val parses the ENTIRE [r8..r9) cleanly!
    push    r8
    push    r9
    mov     rdi, r8
    mov     rsi, r9
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .stc_jv_bad
    mov     rdi, rax
    mov     rsi, [rsp]
    call    _jp_skip_ws
    cmp     rax, [rsp]
    jne     .stc_jv_bad
    pop     r9
    pop     r8
    mov     rdx, r9
    sub     rdx, r8
    jmp     .stc_val_raw
.stc_jv_bad:
    pop     r9
    pop     r8
    jmp     .stc_val_str
.stc_chk_true:
    cmp     rdx, 4
    jne     .stc_val_str
    cmp     dword [r8], 0x65757274          ; "true"
    je      .stc_val_raw
    jmp     .stc_val_str
.stc_chk_false:
    cmp     rdx, 5
    jne     .stc_val_str
    cmp     dword [r8], 0x736c6166          ; "fals"
    jne     .stc_val_str
    cmp     byte [r8 + 4], 'e'
    je      .stc_val_raw
    jmp     .stc_val_str
.stc_chk_null:
    cmp     rdx, 4
    jne     .stc_val_str
    cmp     dword [r8], 0x6c6c756e          ; "null"
    je      .stc_val_raw
    jmp     .stc_val_str
.stc_chk_num:
    ; Strict RFC-8259 number grammar: ^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$
    ; Rejects dates ("2026-12-06"), semver ("1.2.3"), leading zeros ("02138"), lone "-", "1.", "1e"!
    mov     rcx, r8
    cmp     byte [rcx], '-'
    jne     .stc_nm_int
    inc     rcx
    cmp     rcx, r9
    jae     .stc_val_str
.stc_nm_int:
    movzx   eax, byte [rcx]
    cmp     al, '0'
    jne     .stc_nm_nz
    inc     rcx
    jmp     .stc_nm_frac
.stc_nm_nz:
    sub     eax, '1'
    cmp     eax, 8
    ja      .stc_val_str
    inc     rcx
.stc_nm_idig:
    cmp     rcx, r9
    jae     .stc_val_raw
    movzx   eax, byte [rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .stc_nm_frac
    inc     rcx
    jmp     .stc_nm_idig
.stc_nm_frac:
    cmp     rcx, r9
    jae     .stc_val_raw
    cmp     byte [rcx], '.'
    jne     .stc_nm_exp
    inc     rcx
    cmp     rcx, r9
    jae     .stc_val_str
    movzx   eax, byte [rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .stc_val_str
    inc     rcx
.stc_nm_fdig:
    cmp     rcx, r9
    jae     .stc_val_raw
    movzx   eax, byte [rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .stc_nm_exp
    inc     rcx
    jmp     .stc_nm_fdig
.stc_nm_exp:
    cmp     rcx, r9
    jae     .stc_val_raw
    movzx   eax, byte [rcx]
    cmp     al, 'e'
    je      .stc_nm_e1
    cmp     al, 'E'
    jne     .stc_val_str
.stc_nm_e1:
    inc     rcx
    cmp     rcx, r9
    jae     .stc_val_str
    movzx   eax, byte [rcx]
    cmp     al, '+'
    je      .stc_nm_es
    cmp     al, '-'
    jne     .stc_nm_ed0
.stc_nm_es:
    inc     rcx
    cmp     rcx, r9
    jae     .stc_val_str
.stc_nm_ed0:
    movzx   eax, byte [rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .stc_val_str
    inc     rcx
.stc_nm_edig:
    cmp     rcx, r9
    jae     .stc_val_raw
    movzx   eax, byte [rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .stc_val_str
    inc     rcx
    jmp     .stc_nm_edig

.stc_val_raw:
    mov     rsi, r8
    ; rdx = len
    call    .stc_put_raw
    jmp     .stc_pm_lp
.stc_val_str:
    mov     al, '"'
    call    .stc_put_ch
    mov     rsi, r8
    mov     rdx, r9
    sub     rdx, r8
    call    .stc_put_jesc
    mov     al, '"'
    call    .stc_put_ch
    jmp     .stc_pm_lp

.stc_pm_done:
    add     r15, 4                          ; closing "}}" always fits inside 32768B srv_tc_json_buf!
    lea     rsi, [rel s_srv_j_end]
    call    .stc_put_cstr
    lea     rax, [rel srv_tc_json_buf]
    mov     rdx, r14
    sub     rdx, rax
    mov     [rel srv_tc_json_len], edx
    jmp     .stc_ret

.stc_passthrough:
    lea     rax, [rel srv_tc_raw_buf]
    mov     edx, [rel srv_tc_raw_len]
.stc_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.stc_put_ch:
    cmp     r14, r15
    jae     .spch_dn
    mov     [r14], al
    inc     r14
.spch_dn:
    ret

.stc_put_cstr:
.spc_lp:
    mov     al, [rsi]
    test    al, al
    jz      .spc_dn
    cmp     r14, r15
    jae     .spc_dn
    mov     [r14], al
    inc     r14
    inc     rsi
    jmp     .spc_lp
.spc_dn:
    ret
.stc_put_raw:
    xor     ecx, ecx
.spr_lp:
    cmp     rcx, rdx
    jae     .spr_dn
    cmp     r14, r15
    jae     .spr_dn
    mov     al, [rsi + rcx]
    mov     [r14], al
    inc     r14
    inc     rcx
    jmp     .spr_lp
.spr_dn:
    ret
.stc_put_jesc:
    xor     ecx, ecx
.spj_lp:
    cmp     rcx, rdx
    jae     .spj_dn
    lea     rax, [r14 + 6]
    cmp     rax, r15
    jae     .spj_dn
    movzx   eax, byte [rsi + rcx]
    inc     rcx
    cmp     al, '"'
    je      .spj_q
    cmp     al, '\'
    je      .spj_bs
    cmp     al, 10
    je      .spj_nl
    cmp     al, 13
    je      .spj_cr
    cmp     al, 9
    je      .spj_tb
    cmp     al, 0x20
    jb      .spj_lp
    mov     [r14], al
    inc     r14
    jmp     .spj_lp
.spj_q:  mov word [r14], 0x225c
    add     r14, 2
    jmp     .spj_lp
.spj_bs: mov word [r14], 0x5c5c
    add     r14, 2
    jmp     .spj_lp
.spj_nl: mov word [r14], 0x6e5c
    add     r14, 2
    jmp     .spj_lp
.spj_cr: mov word [r14], 0x725c
    add     r14, 2
    jmp     .spj_lp
.spj_tb: mov word [r14], 0x745c
    add     r14, 2
    jmp     .spj_lp
.spj_dn:
    ret

; ============================================================================
; 4. Push Single Generated Token (with transparent XML/JSON tool_call buffering!)
;    srv_emit_token(edi = tok_id, esi = conn_idx, edx = conn_gen)
; ============================================================================
srv_emit_token:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8

    mov     ebx, edi                        ; tok_id
    mov     r12d, esi                       ; conn_idx
    mov     r13d, edx                       ; conn_gen

    ; Only intercept tool_open/tool_close on Chat Completions when tool DFA is enabled!
    cmp     dword [rel g_http_req + HREQ_ENDPOINT], HTTP_EP_CHAT
    jne     .set_direct
    cmp     dword [rel cfg_no_tool_dfa], 0
    jne     .set_direct

    cmp     ebx, [rel srv_tok_tool_open]
    jne     .set_chk_in
    mov     dword [rel srv_tc_in_tool], 1
    mov     dword [rel srv_tc_raw_len], 0
    jmp     .set_ret

.set_chk_in:
    cmp     dword [rel srv_tc_in_tool], 0
    je      .set_direct
    cmp     ebx, [rel srv_tok_tool_close]
    je      .set_flush_tc

    ; Decode token into srv_tok_tmp and append to srv_tc_raw_buf
    mov     edi, ebx
    lea     rsi, [rel srv_tok_tmp]
    mov     edx, 64
    call    tok_decode_to_buf
    test    eax, eax
    jle     .set_ret
    mov     ecx, [rel srv_tc_raw_len]
    lea     edx, [ecx + eax]
    cmp     edx, 32760
    jae     .set_ret
    cld
    lea     rdi, [rel srv_tc_raw_buf]
    add     rdi, rcx
    lea     rsi, [rel srv_tok_tmp]
    mov     ecx, eax
    rep     movsb
    add     [rel srv_tc_raw_len], eax
    jmp     .set_ret

.set_flush_tc:
    mov     dword [rel srv_tc_in_tool], 0
    call    srv_translate_tool_call         ; rax = payload_ptr, edx = payload_len
    push    rax
    push    rdx

    ; 1. Push tool_open token
    mov     edi, [rel srv_tok_tool_open]
    mov     esi, r12d
    mov     edx, r13d
    call    .set_push_id

    ; 2. Push translated JSON payload in 32-byte HTOK_TEXT chunks!
    pop     rbp                             ; rem_len
    pop     rbx                             ; ptr
.set_ch_lp:
    test    rbp, rbp
    jle     .set_ch_dn
    mov     ecx, ebp
    cmp     ecx, 32
    jbe     .set_ch_sz
    mov     ecx, 32
.set_ch_sz:
    lea     rdi, [rel g_http_ev]
    mov     [rdi + HTOK_CONN_IDX], r12d
    mov     [rdi + HTOK_CONN_GEN], r13d
    mov     dword [rdi + HTOK_TOKEN_ID], 0
    mov     dword [rdi + HTOK_FLAGS], 0
    mov     eax, [rel srv_cur_prompt_toks]
    mov     [rdi + HTOK_PROMPT_TOKS], eax
    mov     eax, [rel srv_cur_compl_toks]
    mov     [rdi + HTOK_COMPL_TOKS], eax
    mov     eax, [rel srv_cur_cached_toks]
    mov     [rdi + HTOK_CACHED_TOKS], eax
    mov     [rdi + HTOK_TEXT_LEN], ecx
    push    rcx
    cld
    add     rdi, HTOK_TEXT
    mov     rsi, rbx
    rep     movsb
    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_ev]
    call    http_server_push_token
    pop     rcx
    add     rbx, rcx
    sub     rbp, rcx
    jmp     .set_ch_lp
.set_ch_dn:
    ; 3. Push tool_close token (triggers _http_flush_tool_call -> delta.tool_calls!)
    mov     edi, [rel srv_tok_tool_close]
    mov     esi, r12d
    mov     edx, r13d
    call    .set_push_id
    ; Flush SSE frame over TCP immediately
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once
    jmp     .set_ret

.set_direct:
    mov     edi, ebx
    mov     esi, r12d
    mov     edx, r13d
    call    .set_push_id
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once

.set_ret:
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.set_push_id:
    lea     rax, [rel g_http_ev]
    mov     [rax + HTOK_CONN_IDX], esi
    mov     [rax + HTOK_CONN_GEN], edx
    mov     [rax + HTOK_TOKEN_ID], edi
    mov     dword [rax + HTOK_FLAGS], 0
    mov     ecx, [rel srv_cur_prompt_toks]
    mov     [rax + HTOK_PROMPT_TOKS], ecx
    mov     ecx, [rel srv_cur_compl_toks]
    mov     [rax + HTOK_COMPL_TOKS], ecx
    mov     ecx, [rel srv_cur_cached_toks]
    mov     [rax + HTOK_CACHED_TOKS], ecx
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_http_srv]
    mov     rsi, rax
    jmp     http_server_push_token

; Helper: srv_conn_is_active(edi = conn_idx, esi = conn_gen) -> eax (1 active, 0 stopped/closed)
srv_conn_is_active:
    push    rbx
    mov     ebx, esi
    mov     esi, edi
    lea     rdi, [rel g_http_srv]
    call    _http_conn_ptr
    cmp     dword [rax + HC_FD], 0
    jl      .sca_no
    cmp     [rax + HC_GEN], ebx
    jne     .sca_no
    cmp     dword [rax + HC_STOP_HIT], 0
    jne     .sca_no
    mov     ecx, [rax + HC_STATE]
    cmp     ecx, HCONN_WAIT_GEN
    je      .sca_yes
    cmp     ecx, HCONN_STREAMING
    je      .sca_yes
.sca_no:
    xor     eax, eax
    pop     rbx
    ret
.sca_yes:
    mov     eax, 1
    pop     rbx
    ret

; Callback adapter for coal_poll_holds: (edi=conn_idx, esi=conn_gen, rdx=user_data) -> eax (1/0)
srv_coal_conn_active_cb:
    jmp     srv_conn_is_active

; Send typed HTTP 400 Bad Request context_over_budget JSON directly on an active connection.
; srv_send_ctx_over_budget_400(edi=conn_idx, esi=conn_gen, rdx=prompt_toks,
;                              rcx=max_ctx_toks, r8d=active_slots, r9d=endpoint)
srv_send_ctx_over_budget_400:
    push    rbx
    push    r12
    push    r13
    ; 3 pushes + ret = 32B (16B aligned!)
    mov     ebx, edi
    mov     r12d, esi
    lea     rax, [rel s_srv_p_msgs]
    lea     r10, [rel s_srv_p_prompt]
    cmp     r9d, HTTP_EP_COMPLETIONS
    cmove   rax, r10
    mov     r9, rax
    lea     rdi, [rel srv_err400_buf]
    mov     esi, 1536
    call    http_format_ctx_over_budget_resp
    test    rax, rax
    jle     .scob_ret
    mov     r13, rax
    lea     rdi, [rel g_http_srv]
    mov     esi, ebx
    call    _http_conn_ptr
    cmp     dword [rax + HC_FD], 0
    jl      .scob_ret
    cmp     [rax + HC_GEN], r12d
    jne     .scob_ret
    mov     r12, rax
    inc     qword [rel g_http_srv + HSRV_TOTAL_BAD_REQS]
    xor     eax, eax
    mov     [r12 + HC_KEEP_ALIVE], eax
    mov     [r12 + HC_TX_LEN], rax
    mov     [r12 + HC_TX_SENT], rax
    mov     dword [r12 + HC_STATE], HCONN_WRITE_RESP
    mov     rdi, r12
    lea     rsi, [rel srv_err400_buf]
    mov     rdx, r13
    call    _http_tx_append
    lea     rdi, [rel g_http_srv]
    mov     rsi, r12
    mov     edx, ebx
    call    _http_conn_flush_tx
.scob_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Read-only multimodal detector (zero mmap, zero g_vis_* mutation):
; srv_body_has_image_url(rdi=raw_body, rsi=body_len) -> eax (1 if multimodal, 0 text-only)
srv_body_has_image_url:
    push    rbx
    push    rbp
    push    r12
    push    r13
    ; 4 pushes + ret = 40B; sub rsp, 72 -> 112B (16B aligned!)
    ; [0]=msg_cur, [8]=msgs_end, [16]=part_cur, [24]=cnt_end, [32]=tmp_vs, [40]=tmp_ve, [48]=part_after, [56]=img_s
    sub     rsp, 72
    test    rdi, rdi
    jz      .sbh_no
    test    rsi, rsi
    jz      .sbh_no
    lea     rbp, [rdi + rsi]
    mov     rsi, rbp
    call    _jp_skip_ws
    mov     rdi, rax
    mov     rsi, rbp
    lea     rdx, [rel s_srv_k_msgs]
    lea     rcx, [rsp + 0]
    lea     r8,  [rsp + 8]
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sbh_no
    mov     rax, [rsp + 0]
    test    rax, rax
    jz      .sbh_no
    cmp     byte [rax], '['
    jne     .sbh_no
    inc     rax
    mov     [rsp + 0], rax
.sbh_msg:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    call    _jp_skip_ws
    mov     [rsp + 0], rax
    cmp     rax, [rsp + 8]
    jae     .sbh_no
    cmp     byte [rax], ']'
    je      .sbh_no
    cmp     byte [rax], '{'
    jne     .sbh_mskip
    mov     rdi, rax
    mov     rsi, [rsp + 8]
    lea     rdx, [rel s_srv_k_cnt]
    lea     rcx, [rsp + 16]
    lea     r8,  [rsp + 24]
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sbh_no
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    test    rax, rax
    jz      .sbh_mnx
    cmp     byte [rax], '['
    jne     .sbh_mnx
    inc     rax
    mov     [rsp + 16], rax
.sbh_part:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    call    _jp_skip_ws
    mov     [rsp + 16], rax
    cmp     rax, [rsp + 24]
    jae     .sbh_mnx
    cmp     byte [rax], ']'
    je      .sbh_mnx
    cmp     byte [rax], '{'
    jne     .sbh_pskip
    mov     rdi, rax
    mov     rsi, [rsp + 24]
    lea     rdx, [rel s_srv_k_txt]
    lea     rcx, [rsp + 32]
    xor     r8d, r8d
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sbh_mnx
    mov     [rsp + 48], rax
    mov     rax, [rsp + 32]
    test    rax, rax
    jz      .sbh_chk_img
    cmp     byte [rax], '"'
    je      .sbh_padv
.sbh_chk_img:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    lea     rdx, [rel s_srv_k_img]
    lea     rcx, [rsp + 56]
    xor     r8d, r8d
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sbh_padv
    cmp     qword [rsp + 56], 0
    jne     .sbh_yes
    jmp     .sbh_padv
.sbh_pskip:
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .sbh_mnx
    mov     [rsp + 48], rax
.sbh_padv:
    mov     rdi, [rsp + 48]
    mov     rsi, [rsp + 24]
    call    _jp_step_comma
    test    rax, rax
    jz      .sbh_mnx
    mov     [rsp + 16], rax
    jmp     .sbh_part
.sbh_mskip:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    _jp_skip_val
    test    rax, rax
    jz      .sbh_no
    mov     [rsp + 0], rax
.sbh_mnx:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    call    _jp_step_comma
    test    rax, rax
    jz      .sbh_no
    mov     [rsp + 0], rax
    jmp     .sbh_msg
.sbh_yes:
    mov     eax, 1
    jmp     .sbh_ret
.sbh_no:
    xor     eax, eax
.sbh_ret:
    add     rsp, 72
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Non-blocking inter-chunk epoll_wait(0) + in-flight prefill coalescing queue drain.
; srv_coal_poll_and_drain(edi = cur_leader_pos)
srv_coal_poll_and_drain:
    push    rbx
    push    rbp
    push    r12
    ; 3 pushes + ret = 32B; sub rsp, 32 -> 64B (16B aligned!)
    ; [0]=lt_vs, [8]=lt_ve, [16]=lt_val, [24]=b_salt
    sub     rsp, 32
    mov     ebx, edi

    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once

    lea     rdi, [rel g_coal_ctx]
    mov     esi, ebx
    call    coal_advance_prefill

    cmp     dword [rel g_coal_ctx + CCTX_HOLD_COUNT], 0
    je      .scp_chk_ring
    call    sys_clock_ns
    lea     rdi, [rel g_coal_ctx]
    mov     rsi, rax
    lea     rdx, [rel srv_coal_conn_active_cb]
    xor     ecx, ecx
    call    coal_poll_holds

.scp_chk_ring:
    mov     eax, [rel g_http_srv + HSRV_REQ_HEAD]
    cmp     eax, [rel g_http_srv + HSRV_REQ_TAIL]
    je      .scp_ret

.scp_pop:
    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel srv_coal_tmp_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .scp_ret

    mov     edi, [rel srv_coal_tmp_req + HREQ_CONN_IDX]
    mov     esi, [rel srv_coal_tmp_req + HREQ_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jz      .scp_pop

    ; Skip multimodal requests cleanly without holding (FIFO into ready_q)
    mov     rdi, [rel srv_coal_tmp_req + HREQ_RAW_BODY_PTR]
    mov     rsi, [rel srv_coal_tmp_req + HREQ_RAW_BODY_LEN]
    call    srv_body_has_image_url
    test    eax, eax
    jnz     .scp_push_mm

    ; Match loop_t override when --loop-adapter is active
    mov     qword [rsp + 24], 0
    cmp     dword [rel g_loop_active], 0
    je      .scp_tok
    xor     ebp, ebp                        ; b_loop_t = 0
    mov     rdi, [rel srv_coal_tmp_req + HREQ_RAW_BODY_PTR]
    mov     ecx, [rel srv_coal_tmp_req + HREQ_RAW_BODY_LEN]
    test    rdi, rdi
    jz      .scp_lt_cmp
    test    ecx, ecx
    jz      .scp_lt_cmp
    lea     rsi, [rdi + rcx]
    lea     rdx, [rel m_srv_k_loopt]
    lea     rcx, [rsp + 0]
    lea     r8,  [rsp + 8]
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .scp_lt_cmp
    mov     rdi, [rsp + 0]
    test    rdi, rdi
    jz      .scp_lt_cmp
    mov     rsi, [rsp + 8]
    lea     rdx, [rsp + 16]
    call    _jp_parse_i64
    test    eax, eax
    jz      .scp_lt_cmp
    mov     rax, [rsp + 16]
    cmp     rax, 1
    jl      .scp_lt_cmp
    cmp     rax, 4
    jg      .scp_lt_cmp
    mov     ebp, eax
.scp_lt_cmp:
    cmp     ebp, [rel srv_coal_leader_lt]
    je      .scp_tok
    mov     qword [rsp + 24], 1             ; mismatch salt -> bypass cleanly
    jmp     .scp_push_direct

.scp_tok:
    mov     rdi, [rel srv_coal_tmp_req + HREQ_PROMPT_PTR]
    lea     rsi, [rel srv_coal_tmp_toks]
    mov     edx, 262144
    mov     ecx, 1                          ; raw = 1
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jz      .scp_push_direct
    js      .scp_ovf_256k
    mov     r12d, eax                       ; b_len
    cmp     eax, [rel g_max_seq]
    jbe     .scp_try
    ; Reject over-budget arriving prompt immediately with typed HTTP 400 JSON!
    mov     edi, [rel srv_coal_tmp_req + HREQ_CONN_IDX]
    mov     esi, [rel srv_coal_tmp_req + HREQ_CONN_GEN]
    mov     rdx, r12
    mov     ecx, [rel g_max_seq]
    mov     r8d, 1
    mov     r9d, [rel srv_coal_tmp_req + HREQ_ENDPOINT]
    call    srv_send_ctx_over_budget_400
    jmp     .scp_pop

.scp_ovf_256k:
    mov     ecx, [rel g_max_seq]
    cmp     ecx, 262144
    jbe     .scp_ovf_send
    mov     ecx, 262144
.scp_ovf_send:
    mov     edi, [rel srv_coal_tmp_req + HREQ_CONN_IDX]
    mov     esi, [rel srv_coal_tmp_req + HREQ_CONN_GEN]
    mov     edx, 262145
    mov     r8d, 1
    mov     r9d, [rel srv_coal_tmp_req + HREQ_ENDPOINT]
    call    srv_send_ctx_over_budget_400
    jmp     .scp_pop

.scp_try:
    lea     rdi, [rel srv_coal_tmp_toks]
    mov     esi, r12d
    xor     edx, edx
    call    q38_pfx_peek_longest
    mov     ebp, eax                        ; have_cached

    call    sys_clock_ns
    lea     rsi, [rel srv_coal_try]
    mov     ecx, [rel srv_coal_tmp_req + HREQ_CONN_IDX]
    mov     [rsi + CTRY_CONN_IDX], ecx
    mov     ecx, [rel srv_coal_tmp_req + HREQ_CONN_GEN]
    mov     [rsi + CTRY_CONN_GEN], ecx
    mov     ecx, [rel srv_coal_tmp_req + HREQ_REQ_ID_NUM]
    mov     [rsi + CTRY_REQ_ID], ecx
    mov     [rsi + CTRY_TOK_LEN], r12d
    lea     rdx, [rel srv_coal_tmp_toks]
    mov     [rsi + CTRY_TOKS_PTR], rdx
    mov     rdx, [rsp + 24]
    mov     [rsi + CTRY_NS_SALT], rdx
    mov     [rsi + CTRY_HAVE_CACHED], ebp
    mov     dword [rsi + CTRY_IS_MULTIMODAL], 0
    mov     [rsi + CTRY_NOW_NS], rax
    lea     rdx, [rel srv_coal_tmp_req]
    mov     [rsi + CTRY_PAYLOAD_PTR], rdx
    lea     rdi, [rel g_coal_ctx]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    je      .scp_pop
    jmp     .scp_push_direct

.scp_push_mm:
    lea     rsi, [rel srv_coal_try]
    mov     dword [rsi + CTRY_IS_MULTIMODAL], 1
    lea     rdi, [rel g_coal_ctx]
    call    coal_try_hold                   ; updates stat_bypassed cleanly
.scp_push_direct:
    lea     rdi, [rel g_coal_ctx]
    mov     esi, [rel srv_coal_tmp_req + HREQ_CONN_IDX]
    mov     edx, [rel srv_coal_tmp_req + HREQ_CONN_GEN]
    mov     ecx, [rel srv_coal_tmp_req + HREQ_REQ_ID_NUM]
    mov     r8d, COAL_WAKE_DIRECT
    lea     r9,  [rel srv_coal_tmp_req]
    call    coal_push_ready
    jmp     .scp_pop

.scp_ret:
    add     rsp, 32
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal helper: returns eax=1 iff tok_decode_to_buf(edi) yields 1..31 bytes
; consisting solely of ASCII newline bytes ('\n' = 0x0A or '\r' = 0x0D).
; Conservative: returns 0 on empty/unknown token, >=32 B (possible truncation),
; or any non-newline byte. System V ABI (preserves rbx, rbp, r12-r15).
srv_tok_is_newline:
    sub     rsp, 40                         ; 32B decode buf + 8B -> 16B aligned
    mov     rsi, rsp
    mov     edx, 32
    call    tok_decode_to_buf
    test    eax, eax
    jz      .stnl_no
    cmp     eax, 32
    jae     .stnl_no
    xor     ecx, ecx
.stnl_lp:
    cmp     ecx, eax
    jae     .stnl_yes
    movzx   edx, byte [rsp + rcx]
    cmp     dl, 10                          ; '\n'
    je      .stnl_ok
    cmp     dl, 13                          ; '\r'
    jne     .stnl_no
.stnl_ok:
    inc     ecx
    jmp     .stnl_lp
.stnl_yes:
    mov     eax, 1
    add     rsp, 40
    ret
.stnl_no:
    xor     eax, eax
    add     rsp, 40
    ret

; Internal helper: returns eax=1 iff prompt_buf[0..edx) is a verified
; same-session Turn-2 <think>-strip continuation of srv_live_toks[0..esi)
; diverging at common_len [edi], so --pc-evict-only can safely skip the
; redundant blocking eviction snapshot. Handles both stripped/empty-think
; (<think>\n\n</think>\n\n) continuations (t_off=0) and raw assistant content
; whose leading newlines BPE-merge with "assistant\n" into "\n\n" / "\n\n\n"
; (t_off=1 when live[common_len] is newline directly before <think>, skipping
; 0..2 verified leading newline tokens on both prompt_buf and post-</think>
; srv_live_toks). Conservative: returns 0 on rewind, mismatch, unclosed
; <think>, empty/newline-only EOS, non-newline prefix edit, or common_len==0.
srv_is_evict_think_strip:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (6 pushes + ret + 24 = 80B, 16B aligned):
    ;   [0]=skip_p, [4]=tok_think_close, [8]=live_j, [12]=skip_live
    sub     rsp, 24
    mov     r12d, edi                       ; common_len (zero-extended)
    mov     r13d, esi                       ; live_len
    mov     r14d, edx                       ; prompt_len
    test    r12d, r12d
    jz      .sits_no
    cmp     r12d, r13d
    jae     .sits_no
    cmp     r12d, r14d
    jae     .sits_no
    lea     r15, [rel srv_live_toks]
    lea     rbp, [rel prompt_buf]
    ; Exact/shorter-prompt rewind sets common_len = prompt_len - 1 -> equal tokens.
    mov     eax, [r15 + r12*4]
    cmp     eax, [rbp + r12*4]
    je      .sits_no
    mov     ebx, [rel g_http_srv + HSRV_TOK_THINK_OPEN]
    test    ebx, ebx
    jg      .sits_to_ok
    mov     ebx, HTTP_TOK_THINK_OPEN_DEF
.sits_to_ok:
    cmp     eax, ebx
    je      .sits_toff0
    ; t_off = 1: live[r12] must be a newline token directly preceding <think>,
    ; and prompt[r12] must be a merged newline token replacing it.
    lea     ecx, [r12 + 1]
    cmp     ecx, r13d
    jae     .sits_no
    cmp     [r15 + rcx*4], ebx
    jne     .sits_no
    mov     edi, eax
    call    srv_tok_is_newline
    test    eax, eax
    jz      .sits_no
    mov     edi, [rbp + r12*4]
    call    srv_tok_is_newline
    test    eax, eax
    jz      .sits_no
    inc     r12d                            ; p = common_len + 1; t_idx = common_len + 1
    lea     eax, [r12 + 1]                  ; scan </think> from t_idx + 1
    mov     dword [rsp + 0], 1              ; skip_p = 1 (at most 1 more newline skipped)
    jmp     .sits_find_tc
.sits_toff0:
    lea     eax, [r12 + 1]                  ; scan </think> from common_len + 1
    mov     dword [rsp + 0], 0              ; skip_p = 0 (at most 2 newlines skipped)
.sits_find_tc:
    mov     ecx, [rel g_http_srv + HSRV_TOK_THINK_CLOSE]
    test    ecx, ecx
    jg      .sits_tc_ok
    mov     ecx, HTTP_TOK_THINK_CLOSE_DEF
.sits_tc_ok:
    mov     edx, eax                        ; k (zero-extended)
.sits_scan_tc:
    cmp     edx, r13d
    jae     .sits_no
    cmp     [r15 + rdx*4], ecx
    je      .sits_found_tc
    inc     edx
    jmp     .sits_scan_tc
.sits_found_tc:
    mov     [rsp + 4], ecx                  ; save tok_think_close
    inc     edx
    mov     [rsp + 8], edx                  ; live_j = k + 1
    mov     dword [rsp + 12], 0             ; skip_live = 0
.sits_skip_live:
    cmp     dword [rsp + 12], 2
    jae     .sits_live_ok
    mov     eax, [rsp + 8]
    cmp     eax, r13d
    jae     .sits_no
    mov     edi, [r15 + rax*4]
    call    srv_tok_is_newline
    test    eax, eax
    jz      .sits_live_ok
    inc     dword [rsp + 8]
    inc     dword [rsp + 12]
    jmp     .sits_skip_live
.sits_live_ok:
    mov     eax, [rsp + 8]
    cmp     eax, r13d
    jae     .sits_no
    mov     ecx, [r15 + rax*4]
    cmp     ecx, [rel srv_tok_im_end]
    je      .sits_no
    cmp     dword [rsp + 12], 2
    jb      .sits_skip_p
    mov     edi, ecx
    call    srv_tok_is_newline
    test    eax, eax
    jnz     .sits_no                        ; >2 unmerged leading newlines -> conservative dump
.sits_skip_p:
    cmp     dword [rsp + 0], 2
    jae     .sits_p_ok
    cmp     r12d, r14d
    jae     .sits_no
    mov     edi, [rbp + r12*4]
    call    srv_tok_is_newline
    test    eax, eax
    jz      .sits_p_ok
    inc     r12d
    inc     dword [rsp + 0]
    jmp     .sits_skip_p
.sits_p_ok:
    cmp     r12d, r14d
    jae     .sits_no
    mov     eax, [rbp + r12*4]
    cmp     eax, ebx
    je      .sits_no
    cmp     eax, [rsp + 4]
    je      .sits_no
    cmp     eax, [rel srv_tok_im_end]
    je      .sits_no
    mov     esi, [rsp + 8]                  ; live_j (zero-extended)
    mov     eax, r13d
    sub     eax, esi                        ; rem_live >= 1
    cmp     eax, 4
    jbe     .sits_cap
    mov     eax, 4                          ; need = min(rem_live, 4)
.sits_cap:
    mov     ecx, r14d
    sub     ecx, r12d                       ; rem_p >= 1
    cmp     ecx, eax
    jb      .sits_no
    cmp     eax, 2
    jae     .sits_cmp
    ; 1-token reply tail: skip only if prompt immediately follows with <|im_end|>.
    cmp     ecx, 2
    jb      .sits_no
    mov     ecx, [rbp + r12*4 + 4]
    cmp     ecx, [rel srv_tok_im_end]
    jne     .sits_no
.sits_cmp:
    lea     r8, [r15 + rsi*4]               ; &srv_live_toks[live_j]
    lea     r9, [rbp + r12*4]               ; &prompt_buf[p]
    xor     ecx, ecx
.sits_clp:
    cmp     ecx, eax
    jae     .sits_yes
    mov     edx, [r8 + rcx*4]
    cmp     edx, [r9 + rcx*4]
    jne     .sits_no
    inc     ecx
    jmp     .sits_clp
.sits_yes:
    mov     eax, 1
    jmp     .sits_ret
.sits_no:
    xor     eax, eax
.sits_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 5. Handle One OpenAI Request (Multimodal + Prefix Cache + DFlash2 + Streaming!)
; ============================================================================
serve_handle_one_request:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (152 B -> 6 pushes + ret + 152 = 208B, 16B aligned!):
    ;   [0]=conn_idx, [4]=conn_gen, [8]=n_prompt, [12]=restored_len, [16]=max_gen,
    ;   [20]=n_gen, [24]=ns_salt, [32]=t_req_start, [40]=ttft_ns, [48]=sem_ckpt_pos,
    ;   [52]=parent_slot, [56]=finish_flags, [60]=use_df2, [64]=vis_ns,
    ;   [104]=need_df2_flush, [108]=need_pe_save, [112]=req_wants_sampling,
    ;   [116]=live_commit_ok, [120]=final_pos, [124]=err400_max_ctx, [128]=err400_prompt_toks,
    ;   [136]=prev_sem_ckpt_next (deferred last <|im_end|>+1 while penultimate fires first)
    sub     rsp, 152

    mov     eax, [rel g_http_req + HREQ_CONN_IDX]
    mov     [rsp + 0], eax
    mov     eax, [rel g_http_req + HREQ_CONN_GEN]
    mov     [rsp + 4], eax
    mov     dword [rsp + 104], 0            ; need_df2_flush = 0 (must init before early .sho_err503!)
    mov     dword [rsp + 116], 0            ; live_commit_ok = 0
    mov     dword [rsp + 120], 0            ; final_pos = 0
    mov     dword [rel srv_coal_active], 0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sho_err503
    mov     dword [rel srv_tc_in_tool], 0
    mov     dword [rel srv_tc_raw_len], 0
    mov     qword [rsp + 64], 0
    mov     dword [rsp + 72], 0
    mov     dword [rsp + 76], 0             ; client_aborted = 0
    mov     dword [rsp + 108], 0            ; need_pe_save = 0
    mov     dword [rsp + 112], 0            ; req_wants_sampling = 0
    mov     dword [rel g_sampling_active], 0
    mov     dword [rel g_df2_ring_synced], 0
    mov     dword [rel g_loop_req_t_override], 0
    mov     qword [rel g_pfx_last_restore_ns], 0
    mov     qword [rel g_pfx_last_save_ns], 0
    ; Item #3: Build per-request Pr7SamplerCfg, seed RNG & reset presence bitset!
    movss   xmm0, [rel g_http_req + HREQ_TEMPERATURE]
    movss   [rel g_sampler_cfg + SCFG_TEMPERATURE], xmm0
    movss   xmm1, [rel g_http_req + HREQ_TOP_P]
    movss   [rel g_sampler_cfg + SCFG_TOP_P], xmm1
    mov     eax, [rel g_http_req + HREQ_TOP_K]
    mov     [rel g_sampler_cfg + SCFG_TOP_K], eax
    ; Clamp presence_penalty to [-2.0f, +2.0f] per OpenAI spec
    movss   xmm2, [rel g_http_req + HREQ_PRESENCE_PENALTY]
    ucomiss xmm2, xmm2
    jp      .sho_pp_zero
    maxss   xmm2, [rel srv_f32_neg2]
    minss   xmm2, [rel srv_f32_pos2]
    jmp     .sho_pp_st
.sho_pp_zero:
    xorps   xmm2, xmm2
.sho_pp_st:
    movss   [rel g_sampler_cfg + SCFG_PRESENCE_PENALTY], xmm2
    mov     dword [rel g_sampler_cfg + SCFG_FLAGS], 0
    ; Activate sampling iff temperature > 0.0f OR presence_penalty != 0.0f
    xorps   xmm3, xmm3
    ucomiss xmm0, xmm3
    ja      .sho_samp_on
    ucomiss xmm2, xmm3
    jp      .sho_samp_done
    je      .sho_samp_done
.sho_samp_on:
    mov     dword [rsp + 112], 1
    test    dword [rel g_http_req + HREQ_FLAGS], HTTP_REQF_HAS_SEED
    jz      .sho_rand_seed
    mov     rsi, [rel g_http_req + HREQ_SEED]
    jmp     .sho_do_seed
.sho_rand_seed:
    call    sys_clock_ns
    mov     ecx, [rel g_http_req + HREQ_REQ_ID_NUM]
    xor     rax, rcx
    mov     rsi, rax
.sho_do_seed:
    mov     [rel g_sampler_cfg + SCFG_SEED], rsi
    lea     rdi, [rel g_req_rng]
    call    pr7_rng_seed
    lea     rdi, [rel g_presence_bitset]
    call    pr7_presence_reset
.sho_samp_done:

    mov     rdi, [rel g_http_req + HREQ_RAW_BODY_PTR]
    mov     ecx, [rel g_http_req + HREQ_RAW_BODY_LEN]
    test    rdi, rdi
    jz      .sho_no_loopt
    test    ecx, ecx
    jz      .sho_no_loopt
    lea     rsi, [rdi + rcx]
    lea     rdx, [rel m_srv_k_loopt]
    lea     rcx, [rsp + 80]
    lea     r8,  [rsp + 88]
    call    srv_jp_find_key_cstr
    test    rax, rax
    jz      .sho_no_loopt
    mov     rdi, [rsp + 80]
    test    rdi, rdi
    jz      .sho_no_loopt
    mov     rsi, [rsp + 88]
    lea     rdx, [rsp + 96]
    call    _jp_parse_i64
    test    eax, eax
    jz      .sho_no_loopt
    mov     rax, [rsp + 96]
    cmp     rax, 1
    jl      .sho_no_loopt
    cmp     rax, 4
    jg      .sho_no_loopt
    mov     [rel g_loop_req_t_override], eax
.sho_no_loopt:
    call    q38_loop_ensure_compiled_t
    test    eax, eax
    js      .sho_err503

    call    sys_clock_ns
    mov     [rsp + 32], rax                 ; t_req_start

    ; --- Step A: Extract any multimodal image_url items from raw HTTP body ---
    mov     rdi, [rel g_http_req + HREQ_RAW_BODY_PTR]
    mov     rsi, [rel g_http_req + HREQ_RAW_BODY_LEN]
    call    srv_extract_images_from_body
    test    eax, eax
    js      .sho_err503
    jz      .sho_text_only

    ; Multimodal request: verify vision engine initialized
    cmp     dword [rel g_vis_inited], 0
    je      .sho_err503
    call    q38_vision_prepare_images
    test    rax, rax
    js      .sho_err503
    call    q38_vision_encode_all
    test    rax, rax
    js      .sho_err503
    mov     rax, [rel g_vis_last_ns]
    mov     [rsp + 64], rax
    call    q38_vision_get_hash_salt
    mov     [rsp + 24], rax                 ; cryptographic vision SHA-256 namespace salt!

    ; Encode prompt replacing <image> tags with <|vision_start|><|image_pad|>*N_m<|vision_end|>
    ; Pass full prompt_buf capacity (262144) so over-budget prompts get exact prompt_tokens for HTTP 400 JSON!
    mov     rdi, [rel g_http_req + HREQ_PROMPT_PTR]
    lea     rsi, [rel prompt_buf]
    mov     edx, 262144
    mov     ecx, 1                          ; raw = 1 (http_openai.inc already applied chat template!)
    call    encode_multimodal_prompt
    test    rax, rax
    jz      .sho_err503
    js      .sho_ctx_ovf_256k
    mov     ecx, [rel g_max_seq]
    cmp     rax, rcx
    ja      .sho_ctx_ovf_exact
    mov     r12, rax                        ; n_prompt
    mov     [rsp + 8], r12d
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    call    q38_vision_setup_mrope
    test    rax, rax
    js      .sho_err503
    jmp     .sho_pfx_lookup

.sho_text_only:
    mov     qword [rsp + 24], 0             ; text-only namespace salt = 0
    mov     rdi, [rel g_http_req + HREQ_PROMPT_PTR]
    lea     rsi, [rel prompt_buf]
    mov     edx, 262144
    mov     ecx, 1                          ; raw = 1
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jz      .sho_err503
    js      .sho_ctx_ovf_256k
    mov     ecx, [rel g_max_seq]
    cmp     rax, rcx
    ja      .sho_ctx_ovf_exact
    mov     r12, rax
    mov     [rsp + 8], r12d
    jmp     .sho_pfx_lookup

.sho_ctx_ovf_256k:
    mov     ecx, [rel g_max_seq]
    cmp     ecx, 262144
    jbe     .sho_ctx_ovf_cap
    mov     ecx, 262144
.sho_ctx_ovf_cap:
    mov     rax, 262145
.sho_ctx_ovf_exact:
    mov     [rsp + 128], rax
    mov     [rsp + 124], ecx
    jmp     .sho_err400_ctx

    ; --- Step B: Hybrid DDR4 URC Prefix Cache Lookup + Overlapped NVC3B5 Restore ---
.sho_pfx_lookup:
    mov     dword [rsp + 12], 0             ; restored_len = 0
    mov     dword [rsp + 52], PFX_INVALID_ID ; parent_slot = INVALID
    cmp     dword [rel g_pfx_active], 0
    je      .sho_cold_reset

    ; --pc-evict-only mode: reuse resident GPU slot on in-place extension (0 ms DMA!),
    ; or dump resident slot strictly when evicted by a diverging request with held >= pc_min_tokens!
    cmp     dword [rel g_pc_evict_only], 0
    je      .sho_pfx_urc_lookup
    cmp     dword [rel srv_live_valid], 0
    je      .sho_pfx_urc_lookup
    xor     r8d, r8d                        ; common_prefix = 0 if salt/loop/vision differs
    mov     rax, [rsp + 24]
    cmp     rax, [rel srv_live_ns_salt]
    jne     .sho_eo_chk_dump
    mov     eax, [rel g_loop_req_t_override]
    cmp     eax, [rel srv_live_loop_t]
    jne     .sho_eo_chk_dump
    cmp     dword [rel g_vis_n_images], 0
    jne     .sho_eo_chk_dump
    cmp     dword [rel srv_live_is_mm], 0
    jne     .sho_eo_chk_dump
    lea     rdi, [rel srv_live_toks]
    mov     esi, [rel srv_live_len]
    lea     rdx, [rel prompt_buf]
    mov     ecx, r12d
    call    coal_common_prefix_len
    mov     r8d, eax
    mov     edx, [rel srv_live_len]
    cmp     r8d, edx
    jne     .sho_eo_chk_rewind
    cmp     edx, r12d
    jae     .sho_eo_chk_rewind
    ; Direct in-place GPU continuation: 0 ms restore + 0 ms save!
    mov     [rsp + 12], edx
    mov     [rel g_pfx_last_cached_toks], edx
    mov     eax, [rel srv_live_parent]
    mov     [rsp + 52], eax
    mov     eax, [rel srv_live_df2_synced]
    mov     [rel g_pfx_last_df2_restored], eax
    mov     dword [rel srv_live_valid], 0
    jmp     .sho_find_sem_ckpt
.sho_eo_chk_rewind:
    ; Identical or shorter prompt cannot rewind GPU without reset -> counts as eviction
    cmp     r12d, edx
    ja      .sho_eo_chk_dump
    cmp     r8d, r12d
    jb      .sho_eo_chk_dump
    lea     r8d, [r12d - 1]
.sho_eo_chk_dump:
    push    r8                              ; preserve common_len (5th arg to policy)
    sub     rsp, 8                          ; keep 16B stack alignment before call
    mov     edi, r8d
    mov     esi, [rel srv_live_len]
    mov     edx, r12d
    call    srv_is_evict_think_strip
    add     rsp, 8
    pop     r8
    test    eax, eax
    jnz     .sho_eo_clr
    mov     edi, [rel g_pc_evict_only]
    mov     esi, PC_WHY_EVICT
    mov     edx, [rel srv_live_len]
    mov     ecx, [rel g_pc_min_tokens]
    call    pc_evict_policy_should_dump
    test    eax, eax
    jz      .sho_eo_clr
    ; Temporarily restore evicted slot's df2_synced / rope_delta / loop_t metadata for exact URC snapshot
    mov     r13d, [rel g_df2_ring_synced]
    mov     r14d, [rel g_vis_rope_delta]
    mov     r15d, [rel g_loop_req_t_override]
    mov     eax, [rel srv_live_df2_synced]
    mov     [rel g_df2_ring_synced], eax
    mov     eax, [rel srv_live_rope_delta]
    mov     [rel g_vis_rope_delta], eax
    mov     eax, [rel srv_live_loop_t]
    mov     [rel g_loop_req_t_override], eax
    lea     rdi, [rel srv_live_toks]
    mov     esi, [rel srv_live_len]
    mov     rdx, [rel srv_live_ns_salt]
    mov     ecx, [rel srv_live_parent]
    mov     r8d, PFX_SLF_PROMPT_END
    call    q38_pfx_save_checkpoint
    mov     [rel g_df2_ring_synced], r13d
    mov     [rel g_vis_rope_delta], r14d
    mov     [rel g_loop_req_t_override], r15d
.sho_eo_clr:
    mov     dword [rel srv_live_valid], 0

.sho_pfx_urc_lookup:
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    mov     rdx, [rsp + 24]                 ; ns_salt
    call    q38_pfx_lookup_and_restore
    test    eax, eax
    js      .sho_err503
    jz      .sho_cold_reset
    mov     [rsp + 12], eax                 ; restored_len > 0 (CACHE HIT!)
    mov     ecx, [rel g_pfx_last_slot_id]
    mov     [rsp + 52], ecx
    jmp     .sho_find_sem_ckpt

.sho_cold_reset:
    call    q38_engine_reset
    ; If multimodal, re-apply 3D mRoPE because q38_engine_reset restored 1D RoPE!
    cmp     dword [rel g_vis_n_images], 0
    je      .sho_find_sem_ckpt
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    call    q38_vision_setup_mrope
    test    rax, rax
    js      .sho_err503

    ; --- Step C: Plan Semantic <|im_end|> Checkpoint Positions (penultimate + last turn boundary!) ---
.sho_find_sem_ckpt:
    ; Scan backwards from (n_prompt - 1) down to restored_len for the LAST and PENULTIMATE <|im_end|>!
    ; - Last (idx + 1): captures prefix before "<|im_start|>assistant\n<think>\n" (Turn 2+ continuation hits).
    ; - Penultimate (idx + 1, >= 64, distinct from last, < n_prompt): captures prior turn boundary so
    ;   editing/regenerating the final user turn hits warm COW-shared KV instead of cold full re-prefill.
    ; Stored as an ascending 2-slot queue: [rsp+48] fires first, then promotes [rsp+136] into [rsp+48].
    mov     dword [rsp + 48], 0             ; sem_ckpt_pos (next to fire) = 0 (none)
    mov     dword [rsp + 136], 0            ; prev_sem_ckpt_next (deferred last) = 0 (none)
    cmp     dword [rel g_pfx_active], 0
    je      .sho_prefill_go
    mov     edi, [rel g_pc_evict_only]
    mov     esi, PC_WHY_RELEASE
    mov     edx, r12d
    mov     ecx, [rel g_pc_min_tokens]
    xor     r8d, r8d
    call    pc_evict_policy_should_dump
    test    eax, eax
    jz      .sho_prefill_go
    mov     edx, [rel srv_tok_im_end]
    mov     ecx, r12d
    dec     ecx                             ; start at n_prompt - 1
.sho_sc_im:
    cmp     ecx, [rsp + 12]                 ; must be >= restored_len (so idx + 1 > restored_len)
    jl      .sho_prefill_go
    cmp     [prompt_buf + rcx*4], edx
    je      .sho_found_im
    dec     ecx
    jmp     .sho_sc_im
.sho_found_im:
    lea     eax, [ecx + 1]                  ; include <|im_end|> token in checkpoint!
    cmp     eax, r12d
    jae     .sho_sc_im_prev                 ; if <|im_end|> is very last token, prompt-end covers it; still check penultimate
    mov     [rsp + 48], eax
.sho_sc_im_prev:
    dec     ecx
.sho_sc_im2:
    cmp     ecx, [rsp + 12]                 ; must be >= restored_len (so idx + 1 > restored_len)
    jl      .sho_prefill_go
    cmp     [prompt_buf + rcx*4], edx
    je      .sho_found_im2
    dec     ecx
    jmp     .sho_sc_im2
.sho_found_im2:
    inc     ecx                             ; prev_sem_ckpt_pos = idx + 1
    cmp     ecx, 64                         ; require >= 64 tokens (at least 1 full KV block)
    jb      .sho_prefill_go
    cmp     ecx, r12d
    jae     .sho_prefill_go
    cmp     ecx, [rsp + 48]                 ; distinct from last_sem_ckpt_pos
    je      .sho_prefill_go
    mov     eax, [rsp + 48]
    mov     [rsp + 48], ecx                 ; penultimate fires first (strictly < last)
    mov     [rsp + 136], eax                ; defer last_sem_ckpt_pos (COW-chained onto penultimate!)

    ; --- Step D: Suffix Prefill (pos = restored_len .. n_prompt - 1) ---
.sho_prefill_go:
    ; Item #1: Enable DFlash2 on cold turns (restored_len == 0) OR warm URC hits with restored 5L KV ring!
    xor     eax, eax
    cmp     qword [rel cfg_df2_path], 0
    je      .sho_df2_set
    cmp     dword [rsp + 12], 0
    je      .sho_df2_en
    cmp     dword [rel g_pfx_last_df2_restored], 0
    je      .sho_df2_set
.sho_df2_en:
    mov     eax, 1
.sho_df2_set:
    mov     [rsp + 60], eax
    mov     [rel g_df2_ring_synced], eax

    ; Unified causal loop state init (text + multimodal): sync <think> state up to restored_len!
    call    q38_loop_reset_seq_empty
    lea     rdi, [rel prompt_buf]
    mov     esi, [rsp + 12]
    call    q38_loop_feed_tokens

    ; Feed SAM suffix automaton with full prompt
    call    q38_sam_reset
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    call    q38_sam_feed_prompt

    mov     ebx, [rsp + 12]                 ; pos = restored_len
    xor     r14d, r14d                      ; last next_tok

    ; Register active in-flight text prefill for burst coalescing (zero overhead when prefix-cache off!)
    cmp     dword [rel g_pfx_active], 0
    je      .sho_pp_lp
    cmp     dword [rel g_vis_n_images], 0
    jne     .sho_pp_lp
    cmp     ebx, r12d
    jge     .sho_pp_lp
    lea     rdi, [rel g_coal_ctx]
    lea     rsi, [rel prompt_buf]
    mov     edx, r12d
    mov     ecx, ebx
    xor     r8d, r8d
    call    coal_begin_prefill
    mov     dword [rel srv_coal_active], 1
    mov     eax, [rel g_loop_req_t_override]
    mov     [rel srv_coal_leader_lt], eax
    mov     [rel srv_coal_last_poll], ebx
    ; Single non-blocking epoll_wait(0) before chunk 1 captures simultaneous t=0 burst arrivals!
    mov     edi, ebx
    call    srv_coal_poll_and_drain

.sho_pp_lp:
    cmp     dword [rel srv_coal_active], 0
    je      .sho_pp_no_poll
    mov     eax, ebx
    sub     eax, [rel srv_coal_last_poll]
    cmp     eax, 512
    jb      .sho_pp_chk_at_ckpt
    mov     [rel srv_coal_last_poll], ebx
    mov     edi, ebx
    call    srv_coal_poll_and_drain
.sho_pp_chk_at_ckpt:
    lea     rdi, [rel g_coal_ctx]
    mov     esi, ebx
    call    coal_next_ckpt
    test    eax, eax
    jz      .sho_pp_no_poll
    cmp     eax, ebx
    jne     .sho_pp_no_poll
    ; Leader is already sitting right on a newly requested divergence checkpoint l == ebx
    cmp     ebx, [rsp + 72]
    je      .sho_pp_pre_wake
    lea     rdi, [rel prompt_buf]
    mov     esi, ebx
    mov     rdx, [rsp + 24]
    mov     ecx, [rsp + 52]
    mov     r8d, PFX_SLF_COALESCE
    call    q38_pfx_save_checkpoint
    test    eax, eax
    js      .sho_pp_pre_wake
    mov     [rsp + 52], eax
    mov     [rsp + 72], ebx
.sho_pp_pre_wake:
    lea     rdi, [rel g_coal_ctx]
    mov     esi, ebx
    call    coal_on_ckpt_saved
.sho_pp_no_poll:
    mov     eax, r12d
    sub     eax, ebx
    jle     .sho_pp_done
    mov     edx, 512
    cmp     dword [rel g_tp1_mode], 0
    je      .sho_pp_lim
    mov     edx, 256
.sho_pp_lim:
    cmp     eax, edx
    jbe     .sho_pp_c1
    mov     eax, edx
.sho_pp_c1:
    ; Stop cleanly at semantic <|im_end|> checkpoint boundary if ahead!
    mov     ecx, [rsp + 48]
    cmp     ecx, ebx
    jle     .sho_pp_c1b
    sub     ecx, ebx
    cmp     eax, ecx
    jbe     .sho_pp_c1b
    mov     eax, ecx
.sho_pp_c1b:
    ; Also stop cleanly at next in-flight coalescing divergence checkpoint if ahead!
    cmp     dword [rel srv_coal_active], 0
    je      .sho_pp_c2
    mov     r13d, eax
    lea     rdi, [rel g_coal_ctx]
    mov     esi, ebx
    call    coal_next_ckpt
    mov     ecx, eax
    mov     eax, r13d
    cmp     ecx, ebx
    jle     .sho_pp_c2
    sub     ecx, ebx
    cmp     eax, ecx
    jbe     .sho_pp_c2
    mov     eax, ecx
.sho_pp_c2:
    ; Both --kv-fp4-nope (g_kv_fp4_nope) and --kv-q8 use native B<=512 FA2 up to g_max_seq!
.sho_pp_go:
    lea     rdi, [prompt_buf + rbx*4]
    mov     esi, eax
    call    q38_loop_clip_prefill_chunk
    ; Enable sampling ONLY on the final prefill chunk producing Token 1 (prefix-chunking invariant seed!)
    ; Skip unused prefill tail lm_head/argmax on strictly intermediate chunks.
    xor     ecx, ecx
%ifdef HAVE_PF_SKIP_TAIL
    mov     dword [rel g_pf_skip_tail], 0
%endif
    lea     edx, [ebx + eax]
    cmp     edx, r12d
    jge     .sho_pp_sm_final
%ifdef HAVE_PF_SKIP_TAIL
    mov     dword [rel g_pf_skip_tail], 1
%endif
    jmp     .sho_pp_sm_set
.sho_pp_sm_final:
    mov     ecx, [rsp + 112]
.sho_pp_sm_set:
    mov     [rel g_sampling_active], ecx
    push    rax
    lea     rdi, [prompt_buf + rbx*4]
    mov     esi, eax
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .sho_pp_err
    mov     r14d, eax
    pop     rax

    ; Optional DFlash2 tap slice ingestion (cold turns)
    cmp     dword [rsp + 60], 0
    je      .sho_pp_no_df2
    push    rax
    xor     edi, edi
    mov     esi, eax
    mov     edx, ebx
    call    q38_df2_ingest_tap_slice
    pop     rax
.sho_pp_no_df2:
    add     ebx, eax

    ; Check in-flight coalescing divergence checkpoint AND semantic <|im_end|> boundary (deduplicated!)
    xor     r13d, r13d                      ; is_coal_ckpt = 0
    cmp     dword [rel srv_coal_active], 0
    je      .sho_chk_sem_only
    lea     rdi, [rel g_coal_ctx]
    mov     esi, ebx
    call    coal_advance_prefill
    lea     rdi, [rel g_coal_ctx]
    mov     esi, ebx
    call    coal_next_ckpt
    cmp     eax, ebx
    jne     .sho_chk_sem_only
    mov     r13d, 1
.sho_chk_sem_only:
    test    r13d, r13d
    jnz     .sho_do_coal_ckpt
    ; Did we just land on the semantic <|im_end|> checkpoint boundary? Save it via Overlapped NVC3B5!
    cmp     ebx, [rsp + 48]
    jne     .sho_pp_lp
    mov     dword [rsp + 72], ebx           ; remember last saved semantic ckpt pos
    mov     eax, [rsp + 136]                ; promote deferred last <|im_end|>+1 (or 0)
    mov     [rsp + 48], eax
    mov     dword [rsp + 136], 0
    lea     rdi, [rel prompt_buf]
    mov     esi, ebx
    mov     rdx, [rsp + 24]                 ; ns_salt
    mov     ecx, [rsp + 52]                 ; parent_slot
    mov     r8d, PFX_SLF_SEMANTIC
    mov     eax, r12d
    sub     eax, ebx
    cmp     eax, 64
    jbe     .sho_sem_async
    call    q38_pfx_save_checkpoint
    jmp     .sho_sem_done
.sho_sem_async:
    call    q38_pfx_save_checkpoint_async
.sho_sem_done:
    test    eax, eax
    js      .sho_pp_lp
    mov     [rsp + 52], eax                 ; becomes COW parent for prompt-end checkpoint!
    jmp     .sho_pp_lp

.sho_do_coal_ckpt:
    mov     r8d, PFX_SLF_COALESCE
    cmp     ebx, [rsp + 48]
    jne     .sho_coal_save
    or      r8d, PFX_SLF_SEMANTIC
    mov     eax, [rsp + 136]
    mov     [rsp + 48], eax
    mov     dword [rsp + 136], 0
.sho_coal_save:
    mov     dword [rsp + 72], ebx
    lea     rdi, [rel prompt_buf]
    mov     esi, ebx
    mov     rdx, [rsp + 24]
    mov     ecx, [rsp + 52]
    call    q38_pfx_save_checkpoint
    test    eax, eax
    js      .sho_coal_wake
    mov     [rsp + 52], eax                 ; COW parent for subsequent checkpoints!
.sho_coal_wake:
    lea     rdi, [rel g_coal_ctx]
    mov     esi, ebx
    call    coal_on_ckpt_saved
    jmp     .sho_pp_lp

.sho_pp_err:
    pop     rax
    jmp     .sho_err503

.sho_pp_done:
    ; End leader prefill coalescing window (wakes any uncrossed holds immediately into ready_q)
    cmp     dword [rel srv_coal_active], 0
    je      .sho_pp_coal_done
    mov     dword [rel srv_coal_active], 0
    lea     rdi, [rel g_coal_ctx]
    call    coal_end_prefill
.sho_pp_coal_done:
    mov     dword [rsp + 116], 1            ; live_commit_ok = 1 (GPU holds clean state)
    cmp     dword [rel g_pc_evict_only], 0
    je      .sho_pp_live_done
    cmp     dword [rel g_pfx_active], 0
    je      .sho_pp_live_done
    cld
    lea     rdi, [rel srv_live_toks]
    lea     rsi, [rel prompt_buf]
    mov     ecx, r12d
    rep     movsd
.sho_pp_live_done:
    ; Measure TTFT right when first generated token r14d is ready!
    call    sys_clock_ns
    sub     rax, [rsp + 32]
    mov     [rsp + 40], rax
    mov     eax, [rsp + 112]
    mov     [rel g_sampling_active], eax

    ; Decide whether Prompt-End checkpoint should run AFTER Token 1 wire emit!
    mov     dword [rsp + 108], 0
    cmp     dword [rel g_pfx_active], 0
    je      .sho_pe_decided
    mov     edi, [rel g_pc_evict_only]
    mov     esi, PC_WHY_RELEASE
    mov     edx, r12d
    mov     ecx, [rel g_pc_min_tokens]
    xor     r8d, r8d
    call    pc_evict_policy_should_dump
    test    eax, eax
    jz      .sho_pe_decided
    mov     eax, r12d
    sub     eax, [rsp + 72]
    cmp     dword [rsp + 72], 0
    je      .sho_pe_yes
    cmp     eax, 16
    jbe     .sho_pe_decided
.sho_pe_yes:
    mov     dword [rsp + 108], 1
.sho_pe_decided:

    ; --- Step E: Determine max_gen & Emit Token 1 BEFORE Async KV Checkpoint (Item #2!) ---
    mov     eax, [rel g_http_req + HREQ_MAX_TOKENS]
    test    dword [rel g_http_req + HREQ_FLAGS], HTTP_REQF_HAS_MAX_TOKENS
    jnz     .sho_mg_set
    mov     eax, 512                        ; sensible OpenAI default if max_tokens omitted
.sho_mg_set:
    mov     ecx, [rel g_max_seq]
    sub     ecx, ebx
    jle     .sho_done_len
    cmp     eax, ecx
    jbe     .sho_mg_ok
    mov     eax, ecx
.sho_mg_ok:
    mov     [rsp + 16], eax                 ; max_gen
    mov     dword [rsp + 20], 0             ; n_gen = 0
    mov     dword [rsp + 56], HTTP_TOK_FINISH_LENGTH
    mov     ecx, [rsp + 8]
    mov     [rel srv_cur_prompt_toks], ecx
    mov     ecx, [rsp + 12]
    mov     [rel srv_cur_cached_toks], ecx
    mov     dword [rel srv_cur_compl_toks], 0
    test    eax, eax
    jz      .sho_pe_before_done

    ; Check EOS on Token 1 (r14d) BEFORE emitting over SSE
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .sho_tok1_eos
    cmp     r14, [rax + CTX_EOS_2]
    je      .sho_tok1_eos
    cmp     r14d, [rel srv_tok_im_end]
    je      .sho_tok1_eos

    ; EMIT TOKEN 1 IMMEDIATELY ON THE WIRE BEFORE CHECKPOINTING (0 ms checkpoint stall on TTFT!)
    inc     dword [rsp + 20]
    mov     eax, [rsp + 20]
    mov     [rel srv_cur_compl_toks], eax
    cmp     dword [rel g_sampling_active], 0
    je      .sho_t1_nomark
    lea     rdi, [rel g_presence_bitset]
    mov     esi, r14d
    call    pr7_presence_mark
.sho_t1_nomark:
    mov     edi, r14d
    mov     esi, [rsp + 0]
    mov     edx, [rsp + 4]
    call    srv_emit_token

    ; NOW save Prompt-End checkpoint (sync GDN+conv+DF2 ring+tail blk; completed KV streams ASYNC on COPY4!)
    cmp     dword [rsp + 108], 0
    je      .sho_after_pe_save
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    mov     rdx, [rsp + 24]
    mov     ecx, [rsp + 52]
    mov     r8d, PFX_SLF_PROMPT_END
    call    q38_pfx_save_checkpoint_async
.sho_after_pe_save:
    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    call    srv_conn_is_active
    test    eax, eax
    jz      .sho_log_metrics

    mov     eax, [rsp + 20]
    cmp     eax, [rsp + 16]
    jae     .sho_send_done

    ; Branch: DFlash2 speculative decode (cold OR warm URC-DF2 hit!) vs Plain B=1 decode
    cmp     dword [rsp + 60], 0
    jne     .sho_df2_begin
    jmp     .sho_b1_step

.sho_tok1_eos:
    mov     dword [rsp + 56], HTTP_TOK_FINISH_STOP
.sho_pe_before_done:
    cmp     dword [rsp + 108], 0
    je      .sho_send_done
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    mov     rdx, [rsp + 24]
    mov     ecx, [rsp + 52]
    mov     r8d, PFX_SLF_PROMPT_END
    call    q38_pfx_save_checkpoint_async
    jmp     .sho_send_done

    ; --- Plain B=1 Streaming Decode Loop ---
.sho_b1_lp:
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .sho_send_done
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .sho_hit_eos
    cmp     r14, [rax + CTX_EOS_2]
    je      .sho_hit_eos
    cmp     r14d, [rel srv_tok_im_end]
    je      .sho_hit_eos

    inc     dword [rsp + 20]
    mov     eax, [rsp + 20]
    mov     [rel srv_cur_compl_toks], eax
    cmp     dword [rel g_sampling_active], 0
    je      .sho_b1_nomark
    lea     rdi, [rel g_presence_bitset]
    mov     esi, r14d
    call    pr7_presence_mark
.sho_b1_nomark:
    mov     edi, r14d
    mov     esi, [rsp + 0]
    mov     edx, [rsp + 4]
    call    srv_emit_token

    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    call    srv_conn_is_active
    test    eax, eax
    jz      .sho_log_metrics

    mov     eax, [rsp + 20]
    cmp     eax, [rsp + 16]
    jae     .sho_send_done
.sho_b1_step:
    call    q38_async_kv_poll_hook
    mov     edi, r14d
    call    q38_loop_on_token
    mov     [rel one_tok], r14d
    lea     rdi, [rel one_tok]
    mov     esi, 1
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .sho_err503
    cmp     dword [rel g_pc_evict_only], 0
    je      .sho_b1_nolive
    cmp     ebx, 262144
    jae     .sho_b1_nolive
    lea     rcx, [rel srv_live_toks]
    mov     [rcx + rbx*4], r14d
.sho_b1_nolive:
    mov     r14d, eax
    inc     ebx
    jmp     .sho_b1_lp

    ; --- DFlash2 Lossless Speculative Streaming Decode Loop (Greedy + Probabilistic!) ---
.sho_df2_begin:
    mov     edi, r14d
    call    q38_loop_on_token
    mov     edi, r14d
    call    q38_sam_step_anchor
    mov     edi, ebx
    mov     esi, r14d
    call    q38_df2_begin_decode
    mov     dword [rsp + 104], 1            ; need_df2_flush = 1 (deferred until AFTER [DONE]!)

.sho_df2_lp:
    call    q38_async_kv_poll_hook
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .sho_df2_done
    mov     eax, [rsp + 16]
    sub     eax, [rsp + 20]                 ; rem = max_gen - n_gen
    jle     .sho_df2_done
    mov     edx, [rel g_max_seq]
    sub     edx, ebx
    jle     .sho_df2_done
    cmp     eax, edx
    jbe     .sho_df2_b1
    mov     eax, edx
.sho_df2_b1:
    cmp     eax, 8
    jbe     .sho_df2_b2
    mov     eax, 8
.sho_df2_b2:
    mov     edi, ebx
    mov     esi, eax
    lea     rdx, [rel df2_vids]
    lea     rcx, [rel df2_ttoks]
    call    q38_df2_step
    test    eax, eax
    js      .sho_err503
    mov     ebp, [rel g_df2_last_verify_b]  ; actual verify_B (1..8)
    cmp     dword [rel g_sampling_active], 0
    je      .sho_df2_cnt_ok
    mov     ebp, [rel g_df2_last_prob_n_comm] ; exact lossless rejection commit count (1..verify_B)
.sho_df2_cnt_ok:

    ; Exact lossless greedy acceptance loop (j = 0..verify_B-1, 1:1 with main.asm!)
    xor     r13d, r13d                      ; j = 0
    xor     r15d, r15d                      ; a = 0
.sho_df2_acc:
    cmp     r13d, ebp
    jge     .sho_df2_acc_dn
    lea     rax, [rel df2_ttoks]
    mov     r14d, [rax + r13*4]             ; t_new = target_tok[j]
    lea     r15d, [r13d + 1]                ; a = j + 1
    ; Check EOS BEFORE emitting EOS token over OpenAI stream!
    lea     rcx, [rel g_ctx]
    cmp     r14, [rcx + CTX_EOS_1]
    je      .sho_df2_acc_eos
    cmp     r14, [rcx + CTX_EOS_2]
    je      .sho_df2_acc_eos
    cmp     r14d, [rel srv_tok_im_end]
    je      .sho_df2_acc_eos
    ; Emit accepted token t_new!
    inc     dword [rsp + 20]
    mov     ecx, [rsp + 20]
    mov     [rel srv_cur_compl_toks], ecx
    cmp     dword [rel g_sampling_active], 0
    je      .sho_df2_nomark
    lea     rdi, [rel g_presence_bitset]
    mov     esi, r14d
    call    pr7_presence_mark
.sho_df2_nomark:
    mov     edi, r14d
    call    q38_loop_on_token
    mov     edi, r14d
    mov     esi, [rsp + 0]
    mov     edx, [rsp + 4]
    call    srv_emit_token
    ; Stop immediately if stop sequence triggered or client disconnected!
    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    call    srv_conn_is_active
    test    eax, eax
    jnz     .sho_df2_still_act
    mov     dword [rsp + 76], 1             ; client_aborted = 1
    mov     dword [rsp + 56], HTTP_TOK_FINISH_STOP
    jmp     .sho_df2_acc_dn
.sho_df2_still_act:
    mov     ecx, [rsp + 20]
    cmp     ecx, [rsp + 16]
    jae     .sho_df2_acc_dn
    cmp     dword [rel g_loop_active], 0
    je      .sho_df2_no_thk_brk
    cmp     dword [rel g_loop_cd_mode], 0
    je      .sho_df2_no_thk_brk
    mov     eax, [rel gg_tok_think_open]
    test    eax, eax
    jg      .sho_df2_to_ok
    mov     eax, 248068
.sho_df2_to_ok:
    cmp     r14d, eax
    je      .sho_df2_acc_dn
    mov     eax, [rel gg_tok_think_close]
    test    eax, eax
    jg      .sho_df2_tc_ok
    mov     eax, 248069
.sho_df2_tc_ok:
    cmp     r14d, eax
    je      .sho_df2_acc_dn
.sho_df2_no_thk_brk:
    lea     eax, [r13d + 1]
    cmp     eax, ebp
    jge     .sho_df2_acc_dn
    cmp     dword [rel g_sampling_active], 0
    jne     .sho_df2_acc_nx
    lea     rdx, [rel df2_vids]
    cmp     r14d, [rdx + rax*4]             ; target_tok[j] == verify_ids[j+1]?
    jne     .sho_df2_acc_dn
.sho_df2_acc_nx:
    inc     r13d
    jmp     .sho_df2_acc
.sho_df2_acc_eos:
    mov     dword [rsp + 56], HTTP_TOK_FINISH_STOP
.sho_df2_acc_dn:
    mov     edi, r15d                       ; a
    mov     esi, ebx                        ; old_pos
    mov     edx, r14d                       ; next_anchor
    call    q38_df2_commit_meta
    mov     edi, [rel g_df2_last_mode]
    mov     esi, [rel g_df2_last_k]
    mov     edx, r15d
    mov     rcx, [rel g_df2_last_draft_ns]
    mov     r8,  [rel g_df2_last_verify_ns]
    call    q38_sam_on_step_done
    lea     rdi, [rel df2_ttoks]
    mov     esi, r15d
    call    q38_sam_record_commit
    cmp     dword [rel g_pc_evict_only], 0
    je      .sho_df2_nolive
    xor     ecx, ecx
    lea     r8, [rel df2_vids]
    lea     r9, [rel srv_live_toks]
.sho_df2_lcp:
    cmp     ecx, r15d
    jge     .sho_df2_nolive
    lea     edx, [ebx + ecx]
    cmp     edx, 262144
    jae     .sho_df2_nolive
    mov     eax, [r8 + rcx*4]
    mov     [r9 + rdx*4], eax
    inc     ecx
    jmp     .sho_df2_lcp
.sho_df2_nolive:
    add     ebx, r15d

    cmp     dword [rsp + 76], 0
    jne     .sho_df2_done
    cmp     dword [rsp + 56], HTTP_TOK_FINISH_STOP
    je      .sho_df2_done
    mov     eax, [rsp + 20]
    cmp     eax, [rsp + 16]
    jae     .sho_df2_done
    jmp     .sho_df2_lp

.sho_df2_eos:
    mov     dword [rsp + 56], HTTP_TOK_FINISH_STOP
    jmp     .sho_send_done
.sho_df2_done:
    cmp     dword [rsp + 76], 0
    jne     .sho_log_metrics
    jmp     .sho_send_done

.sho_hit_eos:
    mov     dword [rsp + 56], HTTP_TOK_FINISH_STOP
    jmp     .sho_send_done
.sho_done_len:
    mov     dword [rsp + 56], HTTP_TOK_FINISH_LENGTH

.sho_send_done:
    ; If we were inside an unclosed <tool_call>, keep srv_tc_in_tool=1 so srv_emit_token(tool_close)
    ; enters .set_flush_tc, clears srv_tc_in_tool, and flushes all buffered text cleanly!
    cmp     dword [rel srv_tc_in_tool], 0
    je      .sho_push_done
    mov     edi, [rel srv_tok_tool_close]
    mov     esi, [rsp + 0]
    mov     edx, [rsp + 4]
    call    srv_emit_token

.sho_push_done:
    ; Push final DONE event with exact usage (prompt_tokens, completion_tokens, cached_tokens)!
    lea     rax, [rel g_http_ev]
    mov     ecx, [rsp + 0]
    mov     [rax + HTOK_CONN_IDX], ecx
    mov     ecx, [rsp + 4]
    mov     [rax + HTOK_CONN_GEN], ecx
    mov     dword [rax + HTOK_TOKEN_ID], 0
    mov     ecx, [rsp + 56]
    or      ecx, HTTP_TOK_DONE
    mov     [rax + HTOK_FLAGS], ecx
    mov     ecx, [rsp + 8]
    mov     [rax + HTOK_PROMPT_TOKS], ecx
    mov     ecx, [rsp + 20]
    mov     [rax + HTOK_COMPL_TOKS], ecx
    mov     ecx, [rsp + 12]
    mov     [rax + HTOK_CACHED_TOKS], ecx
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_http_srv]
    mov     rsi, rax
    call    http_server_push_token
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once

.sho_log_metrics:
    mov     [rsp + 120], ebx                ; exact committed GPU token position for --pc-evict-only

    ; Log request metrics (cold/warm TTFT + overlapped NVC3B5 restore/save latency!)
    lea     rdi, [rel m_srv_req1]
    call    sys_write_str
    mov     edi, [rel g_http_req + HREQ_REQ_ID_NUM]
    call    sys_print_u64
    lea     rdi, [rel m_srv_req2]
    call    sys_write_str
    mov     edi, [rsp + 8]
    call    sys_print_u64
    lea     rdi, [rel m_srv_req3]
    call    sys_write_str
    mov     edi, [rsp + 12]
    call    sys_print_u64
    lea     rdi, [rel m_srv_req4]
    call    sys_write_str
    mov     edi, [rsp + 20]
    call    sys_print_u64
    lea     rdi, [rel m_srv_req5]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 40]
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_srv_req6]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_pfx_last_restore_ns]
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_srv_req7]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_pfx_last_save_ns]
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_srv_req8]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 64]
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_srv_req9]
    call    sys_write_str
    jmp     .sho_cleanup

.sho_err400_ctx:
    ; Typed OpenAI HTTP 400 Bad Request context_over_budget JSON (preserves resident GPU slot!)
    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    mov     rdx, [rsp + 128]
    mov     ecx, [rsp + 124]
    mov     r8d, 1
    mov     r9d, [rel g_http_req + HREQ_ENDPOINT]
    call    srv_send_ctx_over_budget_400
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once
    mov     dword [rsp + 116], 0
    jmp     .sho_cleanup

.sho_err503:
    mov     dword [rsp + 116], 0
    mov     dword [rel srv_live_valid], 0
    ; Latch sticky HTTP poison state whenever a GPU timeout occurred so all subsequent
    ; inference and /health requests fail-closed with 503 Service Unavailable.
    mov     eax, [rel g_gpu_poisoned]
    or      [rel g_http_srv + HSRV_POISONED], eax
    lea     rax, [rel g_http_ev]
    mov     ecx, [rsp + 0]
    mov     [rax + HTOK_CONN_IDX], ecx
    mov     ecx, [rsp + 4]
    mov     [rax + HTOK_CONN_GEN], ecx
    mov     dword [rax + HTOK_TOKEN_ID], 0
    mov     dword [rax + HTOK_FLAGS], HTTP_TOK_ERROR
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_http_srv]
    mov     rsi, rax
    call    http_server_push_token
    lea     rdi, [rel g_http_srv]
    xor     esi, esi
    call    http_server_poll_once

.sho_cleanup:
    ; Guarantee any in-flight coalescing holds are released on abort/error paths (zero stranded sockets!)
    cmp     dword [rel srv_coal_active], 0
    je      .sho_cln_coal_ok
    mov     dword [rel srv_coal_active], 0
    lea     rdi, [rel g_coal_ctx]
    call    coal_end_prefill
.sho_cln_coal_ok:
    ; Deferred post-[DONE] flush & async KV fence (0.0 ms added to wire TTFT or [DONE] tail!)
    ; Never submit/fence fresh GPU work once poisoned by a GPU wait timeout.
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sho_cln_poisoned
    cmp     dword [rsp + 104], 0
    je      .sho_cln_no_df2
    call    q38_df2_flush
.sho_cln_no_df2:
    call    q38_pfx_async_fence
    ; Record clean resident GPU slot metadata for --pc-evict-only after deferred flush completes!
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sho_cln_poisoned
    cmp     dword [rel g_pc_evict_only], 0
    je      .sho_cln_poisoned
    cmp     dword [rel g_pfx_active], 0
    je      .sho_cln_poisoned
    cmp     dword [rsp + 116], 0
    je      .sho_cln_poisoned
    mov     eax, [rsp + 120]
    test    eax, eax
    jz      .sho_cln_poisoned
    cmp     eax, 262144
    ja      .sho_cln_poisoned
    mov     [rel srv_live_len], eax
    mov     rax, [rsp + 24]
    mov     [rel srv_live_ns_salt], rax
    mov     eax, [rsp + 52]
    mov     [rel srv_live_parent], eax
    mov     eax, [rsp + 60]
    mov     [rel srv_live_df2_synced], eax
    mov     eax, [rel g_vis_rope_delta]
    mov     [rel srv_live_rope_delta], eax
    mov     eax, [rel g_loop_req_t_override]
    mov     [rel srv_live_loop_t], eax
    xor     eax, eax
    cmp     dword [rel g_vis_n_images], 0
    setne   al
    mov     [rel srv_live_is_mm], eax
    mov     dword [rel srv_live_valid], 1
.sho_cln_poisoned:
    mov     eax, [rel g_gpu_poisoned]
    or      [rel g_http_srv + HSRV_POISONED], eax
    mov     dword [rel g_sampling_active], 0
    mov     dword [rel g_df2_ring_synced], 0
    mov     dword [rel g_loop_req_t_override], 0
    call    srv_free_req_imgs
    add     rsp, 152
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 6. Top-Level Entry: serve_run_openai_loop() -> rax = 0 clean shutdown / -1 err
; ============================================================================
serve_run_openai_loop:
    push    rbx
    push    r12

    ; Parse bind host:port
    mov     rdi, [rel cfg_serve_addr]
    call    srv_parse_host_port

    ; Zero HttpServerConfig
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
    jnz     .sro_mb_ok
    mov     eax, 16
.sro_mb_ok:
    shl     rax, 20
    mov     [rbx + HCFG_MAX_BODY_BYTES], rax
    mov     dword [rbx + HCFG_HDR_TIMEOUT_MS], HTTP_DEFAULT_HDR_TO_MS
    mov     dword [rbx + HCFG_BODY_TIMEOUT_MS], HTTP_DEFAULT_BODY_TO_MS

    ; Model ID
    mov     rdi, [rel cfg_model_id]
    test    rdi, rdi
    jnz     .sro_mid
    lea     rdi, [rel http_def_model]
.sro_mid:
    mov     [rbx + HCFG_MODEL_ID_PTR], rdi
    call    str_len
    mov     [rbx + HCFG_MODEL_ID_LEN], eax

    ; Optional API key
    mov     rdi, [rel cfg_api_key]
    test    rdi, rdi
    jz      .sro_nokey
    mov     [rbx + HCFG_API_KEY_PTR], rdi
    call    str_len
    mov     [rbx + HCFG_API_KEY_LEN], eax
.sro_nokey:

    ; Server flags
    mov     eax, HTTP_CFG_INSTALL_SIGNALS
    cmp     dword [rel srv_bind_ip_be], 0
    jne     .sro_f1
    or      eax, HTTP_CFG_BIND_ANY
.sro_f1:
    cmp     dword [rel cfg_prefill_think], 0
    je      .sro_f2
    or      eax, HTTP_CFG_PREFILL_THINK
.sro_f2:
    cmp     dword [rel cfg_no_think_dfa], 0
    je      .sro_f3
    or      eax, HTTP_CFG_DISABLE_THINK_DFA
.sro_f3:
    cmp     dword [rel cfg_no_tool_dfa], 0
    je      .sro_f4
    or      eax, HTTP_CFG_DISABLE_TOOL_DFA
.sro_f4:
    mov     [rbx + HCFG_FLAGS], eax

    ; Ring-buffer mode (HCFG_ON_REQUEST = 0) + live detokenizer callback!
    mov     qword [rbx + HCFG_ON_REQUEST], 0
    lea     rax, [rel tok_decode_to_buf]
    mov     [rbx + HCFG_ON_DETOKENIZE], rax

    ; Dynamic vocab special-token ID resolution (fallback to Qwen3.8 248K defaults if -1!)
    mov     eax, [rel gg_tok_think_open]
    test    eax, eax
    jg      .sro_to
    mov     eax, HTTP_TOK_THINK_OPEN_DEF
.sro_to:
    mov     [rbx + HCFG_TOK_THINK_OPEN], eax

    mov     eax, [rel gg_tok_think_close]
    test    eax, eax
    jg      .sro_tc
    mov     eax, HTTP_TOK_THINK_CLOSE_DEF
.sro_tc:
    mov     [rbx + HCFG_TOK_THINK_CLOSE], eax

    mov     eax, [rel gg_tok_tool_open]
    test    eax, eax
    jg      .sro_tlo
    mov     eax, HTTP_TOK_TOOL_OPEN_DEF
.sro_tlo:
    mov     [rbx + HCFG_TOK_TOOL_OPEN], eax
    mov     [rel srv_tok_tool_open], eax

    mov     eax, [rel gg_tok_tool_close]
    test    eax, eax
    jg      .sro_tlc
    mov     eax, HTTP_TOK_TOOL_CLOSE_DEF
.sro_tlc:
    mov     [rbx + HCFG_TOK_TOOL_CLOSE], eax
    mov     [rel srv_tok_tool_close], eax

    mov     eax, [rel gg_im_end]
    test    eax, eax
    jg      .sro_ime
    mov     eax, 248046
.sro_ime:
    mov     [rel srv_tok_im_end], eax

    ; Start TCP + epoll server!
    lea     rdi, [rel g_http_srv]
    mov     rsi, rbx
    call    http_server_init
    test    eax, eax
    js      .sro_fail

%ifdef HAVE_NVL_ABORT_PTRS
    ; Register host-mapped GPU NVLink watchdog abort words with SIGINT/SIGTERM handler
    mov     rax, [rel g_nvl_abort_ptrs]
    mov     [rel http_sig_abort_ptrs], rax
    mov     rax, [rel g_nvl_abort_ptrs + 8]
    mov     [rel http_sig_abort_ptrs + 8], rax
%endif

    ; Print startup banner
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
    xor     edi, edi
    cmp     qword [rel cfg_df2_path], 0
    setne   dil
    call    sys_print_u64
    lea     rdi, [rel m_srv_listen6]
    call    sys_write_str

    ; Initialize in-flight prefill coalescing state & resident GPU slot tracker
    mov     dword [rel srv_live_valid], 0
    mov     dword [rel srv_coal_active], 0
    lea     rdi, [rel g_coal_ctx]
    mov     esi, COAL_MIN_SHARED
    mov     rdx, COAL_TIMEOUT_NS
    call    coal_init
    cmp     dword [rel g_pc_evict_only], 0
    je      .sro_loop
    cmp     dword [rel g_pfx_active], 0
    je      .sro_loop
    lea     rdi, [rel m_srv_pceo1]
    call    sys_write_str
    mov     edi, [rel g_pc_min_tokens]
    call    sys_print_u64
    lea     rdi, [rel m_srv_pceo2]
    call    sys_write_str

    ; Main serving event loop!
.sro_loop:
    mov     eax, [rel g_gpu_poisoned]
    or      [rel g_http_srv + HSRV_POISONED], eax
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .sro_shutdown
    cmp     dword [rel g_http_srv + HSRV_STOP_FLAG], 0
    jne     .sro_shutdown

    lea     rdi, [rel g_http_srv]
    mov     esi, 10
    call    http_server_poll_once
    test    rax, rax
    js      .sro_shutdown

.sro_pop_lp:
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .sro_shutdown
    ; Drain woken/bypassed coalescing ready_q first (FIFO, skip disconnected clients!)
    lea     rdi, [rel g_coal_ctx]
    lea     rsi, [rel g_http_req]
    xor     edx, edx
    call    coal_pop_ready
    cmp     eax, 1
    jne     .sro_pop_http
    mov     edi, [rel g_http_req + HREQ_CONN_IDX]
    mov     esi, [rel g_http_req + HREQ_CONN_GEN]
    call    srv_conn_is_active
    test    eax, eax
    jz      .sro_pop_lp
    call    serve_handle_one_request
    jmp     .sro_pop_lp
.sro_pop_http:
    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .sro_loop
    call    serve_handle_one_request
    jmp     .sro_pop_lp

.sro_shutdown:
    lea     rdi, [rel g_coal_ctx]
    call    coal_end_prefill
    mov     dword [rel srv_live_valid], 0
    lea     rdi, [rel m_srv_bye]
    call    sys_write_str
    mov     qword [rel http_sig_abort_ptrs], 0
    mov     qword [rel http_sig_abort_ptrs + 8], 0
    lea     rdi, [rel g_http_srv]
    call    http_server_destroy
    call    q38_pr4_shutdown
    xor     eax, eax
    cmp     dword [rel g_gpu_poisoned], 0
    je      .sro_ret_clean
    mov     rax, -1
.sro_ret_clean:
    pop     r12
    pop     rbx
    ret

.sro_fail:
    lea     rdi, [rel m_srv_init_err]
    call    sys_write_str
    mov     rax, -1
    pop     r12
    pop     rbx
    ret

%endif ; SERVE_RUNTIME_INC
