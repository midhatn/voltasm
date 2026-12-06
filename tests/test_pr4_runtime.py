"""CPU runtime unit tests for PR #4 subsystems and Vision hardening fixes:
  1. Pure-NASM OpenAI HTTP/SSE server (http_openai.inc): .text < 16 KiB,
     live loopback TCP /health, /v1/models, CORS OPTIONS, Bearer 401/200,
     400/404/405, streaming SSE <think> -> reasoning_content (0 leak),
     <tool_call> -> tool_calls, usage.prompt_tokens_details.cached_tokens,
     [DONE], and multimodal image_url -> <image> emission.
  2. 256K Hybrid DDR4 Prefix Cache (prefix_cache_x86.inc): COW sharing,
     semantic <|im_end|> & PFX_SLF_PROMPT_END, 3-way namespace_salt isolation,
     i32 rope_delta persistence, and PFX_SLF_DMA_INFLIGHT eviction guard.
  3. Vision hardening fixes (FIX1-FIX7): vis_smart_resize(3200, 16) <= max_px,
     vis_sha256 geometry mix (250x260 != 260x250), CLI --vision-resident
     rejection (FIX6), and CLI PR #4 flag bounds checks.
  4. AVX2 HGCA-Exact attention (hgca_avx2.inc): single-pass & 2-shard
     hgca_lse_merge_avx2 vs IEEE-754 float64 reference on Q8_0_64 KV (L=131,
     outlier scales 1000.0).
  5. Continuous batching scheduler (parallel_batch_runtime.inc): B=16 slot
     lifecycle, pruning, compaction, and BN=1/16/32 tile selection.
"""
import base64
import json
import math
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cpu_has_avx2_fma():
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return False
    txt = cpuinfo.read_text(encoding="utf-8", errors="replace")
    return (" avx2 " in txt or "\tavx2" in txt or " avx2\n" in txt) and (
        " fma " in txt or "\tfma" in txt or " fma\n" in txt
    )


def _build_nasm_exe(tdp, name, asm_src, extra_objs=()):
    asm_path = tdp / f"{name}.asm"
    obj_path = tdp / f"{name}.o"
    exe_path = tdp / name
    asm_path.write_text(asm_src, encoding="utf-8")
    subprocess.run(
        [
            "nasm",
            "-Werror",
            "-f",
            "elf64",
            f"-I{REPO_ROOT / 'engine/runtime'}",
            f"-I{REPO_ROOT / 'engine/qwen38'}",
            f"-I{REPO_ROOT / 'engine/driver'}",
            "-o",
            str(obj_path),
            str(asm_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ld",
            "-static",
            "-nostdlib",
            "-z",
            "noexecstack",
            "-o",
            str(exe_path),
            str(obj_path),
            *[str(p) for p in extra_objs],
        ],
        check=True,
    )
    return obj_path, exe_path


HTTP_HARNESS_ASM = r"""
bits 64
default rel
%include "http_openai.inc"

global _start

section .rodata
s_model_id:     db "voltasm-test-27b", 0
s_api_key:      db "test-secret-key", 0
s_tok_t0:       db "plan", 0
s_tok_c0:       db "Answer: 42", 0
s_tok_tc:       db '{"name":"ping","arguments":{"x":1}}', 0
s_img_marker:   db "<image>", 0
s_tok_img_ok:   db "IMG_TAG_OK", 0
s_tok_img_no:   db "IMG_TAG_NO", 0
s_nl:           db 10

section .bss
alignb 64
g_cfg:          resb HCFG_SIZE
g_srv:          resb HSRV_SIZE
g_req:          resb HREQ_SIZE
g_ev:           resb HTOK_SIZE
g_port_buf:     resb 32

section .text

; Fake detokenizer: (edi=tok_id, rsi=dst, edx=cap, rcx=user_data) -> rax = bytes
my_detok:
    lea     r8, [rel s_tok_t0]
    mov     r9d, 4
    cmp     edi, 100
    je      .cp
    lea     r8, [rel s_tok_c0]
    mov     r9d, 10
    cmp     edi, 101
    je      .cp
    lea     r8, [rel s_tok_tc]
    mov     r9d, 35
    cmp     edi, 102
    je      .cp
    lea     r8, [rel s_tok_img_ok]
    mov     r9d, 10
    cmp     edi, 103
    je      .cp
    lea     r8, [rel s_tok_img_no]
    mov     r9d, 10
    cmp     edi, 104
    je      .cp
    xor     eax, eax
    ret
.cp:
    cmp     r9d, edx
    jbe     .cp_ok
    mov     r9d, edx
.cp_ok:
    xor     eax, eax
.cp_lp:
    cmp     eax, r9d
    jae     .cp_dn
    mov     r10b, [r8 + rax]
    mov     [rsi + rax], r10b
    inc     eax
    jmp     .cp_lp
.cp_dn:
    ret

; push_tok(edi=tok_id, esi=flags, edx=cached_toks)
push_tok:
    lea     rax, [rel g_ev]
    mov     r8d, [rel g_req + HREQ_CONN_IDX]
    mov     [rax + HTOK_CONN_IDX], r8d
    mov     r8d, [rel g_req + HREQ_CONN_GEN]
    mov     [rax + HTOK_CONN_GEN], r8d
    mov     [rax + HTOK_TOKEN_ID], edi
    mov     [rax + HTOK_FLAGS], esi
    mov     dword [rax + HTOK_PROMPT_TOKS], 20
    mov     dword [rax + HTOK_COMPL_TOKS], 4
    mov     [rax + HTOK_CACHED_TOKS], edx
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_srv]
    mov     rsi, rax
    jmp     http_server_push_token

; Check whether [rdi .. rdi+rsi) contains "<image>" (7 bytes) -> eax = 1/0
has_img_tag:
    cmp     rsi, 7
    jb      .no
    sub     rsi, 6
    xor     ecx, ecx
.lp:
    cmp     rcx, rsi
    jae     .no
    cmp     dword [rdi + rcx], 0x616d693c       ; "<ima"
    jne     .nx
    cmp     word [rdi + rcx + 4], 0x6567        ; "ge"
    jne     .nx
    cmp     byte [rdi + rcx + 6], '>'
    je      .yes
.nx:
    inc     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; Print u32 eax + '\n' to stdout (fd=1)
print_u32_nl:
    lea     rdi, [rel g_port_buf + 24]
    mov     byte [rdi], 10
    mov     r8d, 10
.d:
    dec     rdi
    xor     edx, edx
    div     r8d
    add     dl, '0'
    mov     [rdi], dl
    test    eax, eax
    jnz     .d
    lea     rdx, [rel g_port_buf + 25]
    sub     rdx, rdi
    mov     rsi, rdi
    mov     edi, 1
    mov     eax, SYS_write
    syscall
    ret

_start:
    ; Populate HttpServerConfig on loopback port 0 (ephemeral) with API key + prefill think!
    lea     rbx, [rel g_cfg]
    mov     dword [rbx + HCFG_BIND_IPV4_BE], HTTP_LOOPBACK_BE
    mov     word  [rbx + HCFG_PORT], 0
    mov     word  [rbx + HCFG_MAX_CONNS], 16
    mov     qword [rbx + HCFG_MAX_BODY_BYTES], 1048576
    mov     dword [rbx + HCFG_HDR_TIMEOUT_MS], 5000
    mov     dword [rbx + HCFG_BODY_TIMEOUT_MS], 5000
    lea     rax, [rel s_model_id]
    mov     [rbx + HCFG_MODEL_ID_PTR], rax
    mov     dword [rbx + HCFG_MODEL_ID_LEN], 16
    mov     dword [rbx + HCFG_FLAGS], (HTTP_CFG_INSTALL_SIGNALS | HTTP_CFG_PREFILL_THINK)
    lea     rax, [rel s_api_key]
    mov     [rbx + HCFG_API_KEY_PTR], rax
    mov     dword [rbx + HCFG_API_KEY_LEN], 15
    lea     rax, [rel my_detok]
    mov     [rbx + HCFG_ON_DETOKENIZE], rax
    mov     dword [rbx + HCFG_TOK_THINK_OPEN],  HTTP_TOK_THINK_OPEN_DEF
    mov     dword [rbx + HCFG_TOK_THINK_CLOSE], HTTP_TOK_THINK_CLOSE_DEF
    mov     dword [rbx + HCFG_TOK_TOOL_OPEN],   HTTP_TOK_TOOL_OPEN_DEF
    mov     dword [rbx + HCFG_TOK_TOOL_CLOSE],  HTTP_TOK_TOOL_CLOSE_DEF

    lea     rdi, [rel g_srv]
    mov     rsi, rbx
    call    http_server_init
    test    rax, rax
    js      .die

    ; Print bound port to stdout so Python test driver connects immediately
    movzx   eax, word [rel g_srv + HSRV_BOUND_PORT]
    call    print_u32_nl

.loop:
    cmp     dword [rel g_srv + HSRV_STOP_FLAG], 0
    jne     .done
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .done
    lea     rdi, [rel g_srv]
    mov     esi, 20
    call    http_server_poll_once

    lea     rdi, [rel g_srv]
    lea     rsi, [rel g_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .loop

    ; Check if prompt has "<image>" -> emit IMG_TAG_OK; else emit think + content + tool_call!
    mov     rdi, [rel g_req + HREQ_PROMPT_PTR]
    mov     rsi, [rel g_req + HREQ_PROMPT_LEN]
    call    has_img_tag
    test    eax, eax
    jz      .emit_rich

    mov     edi, HTTP_TOK_THINK_CLOSE_DEF
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    mov     edi, 103
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    xor     edi, edi
    mov     esi, (HTTP_TOK_DONE | HTTP_TOK_FINISH_STOP)
    mov     edx, 12
    call    push_tok
    jmp     .loop

.emit_rich:
    ; Prefilled think mode -> 100 goes to reasoning_content, </think> closes it,
    ; 101 goes to content, <tool_call>+102+</tool_call> emits tool_calls!
    mov     edi, 100
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    mov     edi, HTTP_TOK_THINK_CLOSE_DEF
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    mov     edi, 101
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    mov     edi, HTTP_TOK_TOOL_OPEN_DEF
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    mov     edi, 102
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    mov     edi, HTTP_TOK_TOOL_CLOSE_DEF
    xor     esi, esi
    xor     edx, edx
    call    push_tok
    xor     edi, edi
    mov     esi, (HTTP_TOK_DONE | HTTP_TOK_FINISH_TOOL_CALLS)
    mov     edx, 17
    call    push_tok
    jmp     .loop

.done:
    lea     rdi, [rel g_srv]
    call    http_server_destroy
    xor     edi, edi
    mov     eax, 231
    syscall
.die:
    mov     edi, 1
    mov     eax, 231
    syscall
"""


PFX_HARNESS_ASM = r"""
bits 64
default rel
%include "prefix_cache_x86.inc"

global _start

section .bss
alignb 64
g_cfg:      resb PFX_CFG_SIZE
g_ctx:      resb 512
g_toks:     resd 256
g_toks2:    resd 256
g_matched:  resd 1
g_rdelta:   resd 1

section .text
_start:
    ; Init small 3-slot, 8-kv-blk DDR4 cache (1 rank, 64B GDN, 64B KV blk, blk_toks=64)
    lea     rbx, [rel g_cfg]
    mov     qword [rbx + PFX_CFG_RAM_BUDGET], 0
    mov     qword [rbx + PFX_CFG_ARENA_PTR], 0
    mov     qword [rbx + PFX_CFG_GDN_BYTES], 64
    mov     dword [rbx + PFX_CFG_KV_BLK_BYTES], 64
    mov     dword [rbx + PFX_CFG_BLK_TOKS], 64
    mov     dword [rbx + PFX_CFG_MAX_SLOTS], 3
    mov     dword [rbx + PFX_CFG_MAX_KV_BLKS], 8
    mov     dword [rbx + PFX_CFG_MAX_BLKS_SLOT], 16
    mov     dword [rbx + PFX_CFG_MAX_TOKS_SLOT], 512
    mov     dword [rbx + PFX_CFG_N_RANKS], 1
    mov     dword [rbx + PFX_CFG_FLAGS], PFX_CFGF_NO_HUGETLB
    mov     dword [rbx + PFX_CFG_STRIDE], 2048
    mov     dword [rbx + PFX_CFG_SEM_TOK], 248046

    lea     rdi, [rel g_ctx]
    mov     rsi, rbx
    xor     edx, edx
    call    pfx_init
    test    rax, rax
    js      .f1

    ; Fill g_toks[0..199] = 1000..1199
    xor     ecx, ecx
    lea     rdi, [rel g_toks]
.ft:
    lea     eax, [ecx + 1000]
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, 200
    jb      .ft

    ; 1. Insert slot A (len=128, 2 KV blocks, SEMANTIC, salt=0, rope_delta=-56)
    lea     rdi, [rel g_ctx]
    mov     esi, -56
    call    pfx_set_rope_delta

    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    mov     ecx, 2
    xor     r8d, r8d
    mov     r9d, PFX_INVALID_ID
    push    qword PFX_SLF_SEMANTIC
    call    pfx_insert_checkpoint_cow
    add     rsp, 8
    test    rax, rax
    js      .f2
    mov     r12d, eax                           ; slot_a

    ; Verify rope_delta == -56 persisted on slot_a!
    lea     rdi, [rel g_ctx]
    mov     esi, r12d
    lea     rdx, [rel g_rdelta]
    call    pfx_slot_get_rope_delta
    test    rax, rax
    js      .f3
    cmp     dword [rel g_rdelta], -56
    jne     .f3

    ; 2. Insert child slot B (len=192, 3 KV blocks, COW parent=slot_a, PROMPT_END)
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 192
    mov     ecx, 3
    xor     r8d, r8d
    mov     r9d, r12d
    push    qword PFX_SLF_PROMPT_END
    call    pfx_insert_checkpoint_cow
    add     rsp, 8
    test    rax, rax
    js      .f4
    mov     r13d, eax                           ; slot_b

    ; Verify COW sharing: slot_a & slot_b must have IDENTICAL host ptr for KV block 0!
    lea     rdi, [rel g_ctx]
    mov     esi, r12d
    xor     edx, edx
    xor     ecx, ecx
    call    pfx_handle_read_kv_block
    mov     r14, rax
    lea     rdi, [rel g_ctx]
    mov     esi, r13d
    xor     edx, edx
    xor     ecx, ecx
    call    pfx_handle_read_kv_block
    test    r14, r14
    jz      .f5
    cmp     rax, r14
    jne     .f5

    ; 3. Longest prefix lookup on 200 tokens (salt=0) -> hits slot_b (len=192)!
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 200
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    cmp     eax, r13d
    jne     .f6
    cmp     dword [rel g_matched], 192
    jne     .f6

    ; 4. Namespace salt isolation: switch salt -> 0xCAFEBABE12345678 -> MUST MISS on identical tokens!
    lea     rdi, [rel g_ctx]
    mov     rsi, 0xCAFEBABE12345678
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 200
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    cmp     eax, PFX_ERR_NOTFOUND
    jne     .f7

    ; 5. 4-path PFX_SLF_DMA_INFLIGHT eviction guard:
    ;    Mark slot_a AND slot_b DMA_INFLIGHT, fill 3rd slot (slot_c), then try to insert 4th slot ->
    ;    slot_a and slot_b MUST NOT be evicted! (Only slot_c can be evicted; if slot_c also inflight -> OOM!)
    lea     rdi, [rel g_ctx]
    mov     esi, r12d
    mov     edx, PFX_SLF_DMA_INFLIGHT
    xor     ecx, ecx
    call    pfx_slot_set_flags
    lea     rdi, [rel g_ctx]
    mov     esi, r13d
    mov     edx, PFX_SLF_DMA_INFLIGHT
    xor     ecx, ecx
    call    pfx_slot_set_flags

    ; Fill slot 3 (salt=0xCAFEBABE12345678, len=64)
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 64
    mov     ecx, 1
    xor     r8d, r8d
    mov     r9d, PFX_INVALID_ID
    push    qword PFX_SLF_PROMPT_END
    call    pfx_insert_checkpoint_cow
    add     rsp, 8
    test    rax, rax
    js      .f8
    mov     r15d, eax                           ; slot_c
    ; Mark slot_c ALSO inflight -> ALL 3 slots protected -> 4th insert MUST return PFX_ERR_OOM!
    lea     rdi, [rel g_ctx]
    mov     esi, r15d
    mov     edx, PFX_SLF_DMA_INFLIGHT
    xor     ecx, ecx
    call    pfx_slot_set_flags

    ; Different token stream g_toks2[0..63] = 5000..5063
    xor     ecx, ecx
    lea     rdi, [rel g_toks2]
.ft2:
    lea     eax, [ecx + 5000]
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, 64
    jb      .ft2

    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks2]
    mov     edx, 64
    mov     ecx, 1
    xor     r8d, r8d
    mov     r9d, PFX_INVALID_ID
    push    qword PFX_SLF_PROMPT_END
    call    pfx_insert_checkpoint_cow
    add     rsp, 8
    cmp     rax, PFX_ERR_OOM
    jne     .f9

    ; Clear DMA_INFLIGHT on slot_c -> 4th insert MUST succeed by evicting slot_c while slot_a/b stay intact!
    lea     rdi, [rel g_ctx]
    mov     esi, r15d
    xor     edx, edx
    mov     ecx, PFX_SLF_DMA_INFLIGHT
    call    pfx_slot_set_flags

    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks2]
    mov     edx, 64
    mov     ecx, 1
    xor     r8d, r8d
    mov     r9d, PFX_INVALID_ID
    push    qword PFX_SLF_PROMPT_END
    call    pfx_insert_checkpoint_cow
    add     rsp, 8
    test    rax, rax
    js      .f10

    ; Confirm slot_b (salt=0) is STILL intact!
    lea     rdi, [rel g_ctx]
    xor     esi, esi
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 200
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    cmp     eax, r13d
    jne     .f11

    lea     rdi, [rel g_ctx]
    call    pfx_destroy
    xor     edi, edi
    mov     eax, 231
    syscall

.f1:  mov edi, 11
      jmp .ex
.f2:  mov edi, 12
      jmp .ex
.f3:  mov edi, 13
      jmp .ex
.f4:  mov edi, 14
      jmp .ex
.f5:  mov edi, 15
      jmp .ex
.f6:  mov edi, 16
      jmp .ex
.f7:  mov edi, 17
      jmp .ex
.f8:  mov edi, 18
      jmp .ex
.f9:  mov edi, 19
      jmp .ex
.f10: mov edi, 20
      jmp .ex
.f11: mov edi, 21
.ex:
      mov eax, 231
      syscall
"""


VIS_FIX_HARNESS_ASM = r"""
bits 64
default rel
%include "vision_runtime.inc"

global _start

section .bss
alignb 64
out_h:      resd 1
out_w:      resd 1
rgb_buf:    resb 1024
mix_a:      resb 40
mix_b:      resb 40
dig_a:      resb 32
dig_b:      resb 32

section .text
_start:
    ; FIX3 Case A: 3200 x 16 with min=max=65536 -> h_out*w_out MUST be <= 65536 and multiples of 32!
    mov     edi, 3200
    mov     esi, 16
    mov     edx, 65536
    mov     ecx, 65536
    lea     r8,  [rel out_h]
    lea     r9,  [rel out_w]
    call    vis_smart_resize
    test    eax, eax
    jnz     .f1
    mov     eax, [rel out_h]
    mov     ecx, [rel out_w]
    test    eax, 31
    jnz     .f2
    test    ecx, 31
    jnz     .f2
    imul    eax, ecx
    cmp     eax, 65536
    ja      .f3

    ; FIX3 Case B: 16 x 3200 (transposed 200:1) -> h_out*w_out MUST also be <= 65536!
    mov     edi, 16
    mov     esi, 3200
    mov     edx, 65536
    mov     ecx, 65536
    lea     r8,  [rel out_h]
    lea     r9,  [rel out_w]
    call    vis_smart_resize
    test    eax, eax
    jnz     .f4
    mov     eax, [rel out_h]
    mov     ecx, [rel out_w]
    imul    eax, ecx
    cmp     eax, 65536
    ja      .f5

    ; FIX2: Identical RGB24 payload with (250, 260) vs (260, 250) -> SHA256(SHA256(rgb)||le32(w)||le32(h)) MUST differ!
    lea     rdi, [rel rgb_buf]
    xor     ecx, ecx
.fr:
    mov     [rdi + rcx], cl
    inc     ecx
    cmp     ecx, 1024
    jb      .fr

    lea     rdi, [rel rgb_buf]
    mov     esi, 1024
    lea     rdx, [rel mix_a]
    call    vis_sha256
    mov     dword [rel mix_a + 32], 250
    mov     dword [rel mix_a + 36], 260
    lea     rdi, [rel mix_a]
    mov     esi, 40
    lea     rdx, [rel dig_a]
    call    vis_sha256

    lea     rdi, [rel rgb_buf]
    mov     esi, 1024
    lea     rdx, [rel mix_b]
    call    vis_sha256
    mov     dword [rel mix_b + 32], 260
    mov     dword [rel mix_b + 36], 250
    lea     rdi, [rel mix_b]
    mov     esi, 40
    lea     rdx, [rel dig_b]
    call    vis_sha256

    ; Compare 32-byte digests: MUST differ!
    lea     r8, [rel dig_a]
    lea     r9, [rel dig_b]
    xor     ecx, ecx
    xor     edx, edx
.cmp:
    mov     al, [r8 + rcx]
    xor     al, [r9 + rcx]
    or      dl, al
    inc     ecx
    cmp     ecx, 32
    jb      .cmp
    test    dl, dl
    jz      .f6

    xor     edi, edi
    mov     eax, 231
    syscall

.f1: mov edi, 11
     jmp .ex
.f2: mov edi, 12
     jmp .ex
.f3: mov edi, 13
     jmp .ex
.f4: mov edi, 14
     jmp .ex
.f5: mov edi, 15
     jmp .ex
.f6: mov edi, 16
.ex:
     mov eax, 231
     syscall
"""


HGCA_HARNESS_ASM = r"""
bits 64
default rel
%include "hgca_avx2.inc"

global _start

section .bss
alignb 64
p_full:     resb HGCA_P_SIZE
p_s0:       resb HGCA_P_SIZE
p_s1:       resb HGCA_P_SIZE
in_q:       resd (6 * 256)
in_kq8:     resb (131 * 256)
in_ksc:     resd (131 * 4)
in_vq8:     resb (131 * 256)
in_vsc:     resd (131 * 4)
out_full:   resd (6 * 256)
out_s0:     resd (6 * 256)
out_s1:     resd (6 * 256)
m_full:     resd 6
l_full:     resd 6
m_s0:       resd 6
l_s0:       resd 6
m_s1:       resd 6
l_s1:       resd 6

section .text
read_exact:
    ; (rdi=dst, rsi=bytes)
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.r:
    test    r12, r12
    jz      .d
    xor     edi, edi
    mov     rsi, rbx
    mov     rdx, r12
    xor     eax, eax                            ; SYS_read
    syscall
    test    rax, rax
    jle     .err
    add     rbx, rax
    sub     r12, rax
    jmp     .r
.d:
    pop     r12
    pop     rbx
    ret
.err:
    mov     edi, 99
    mov     eax, 231
    syscall

write_exact:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.w:
    test    r12, r12
    jz      .d
    mov     edi, 1
    mov     rsi, rbx
    mov     rdx, r12
    mov     eax, 1                              ; SYS_write
    syscall
    test    rax, rax
    jle     .err
    add     rbx, rax
    sub     r12, rax
    jmp     .w
.d:
    pop     r12
    pop     rbx
    ret
.err:
    mov     edi, 98
    mov     eax, 231
    syscall

_start:
    lea     rdi, [rel in_q]
    mov     rsi, (6 * 256 * 4)
    call    read_exact
    lea     rdi, [rel in_kq8]
    mov     rsi, (131 * 256)
    call    read_exact
    lea     rdi, [rel in_ksc]
    mov     rsi, (131 * 4 * 4)
    call    read_exact
    lea     rdi, [rel in_vq8]
    mov     rsi, (131 * 256)
    call    read_exact
    lea     rdi, [rel in_vsc]
    mov     rsi, (131 * 4 * 4)
    call    read_exact

    ; 1. Single-pass L=131 (B=6)
    lea     rbx, [rel p_full]
    lea     rax, [rel in_q]
    mov     [rbx + HGCA_P_Q_PTR], rax
    lea     rax, [rel in_kq8]
    mov     [rbx + HGCA_P_K_Q8_PTR], rax
    lea     rax, [rel in_ksc]
    mov     [rbx + HGCA_P_K_SC_PTR], rax
    lea     rax, [rel in_vq8]
    mov     [rbx + HGCA_P_V_Q8_PTR], rax
    lea     rax, [rel in_vsc]
    mov     [rbx + HGCA_P_V_SC_PTR], rax
    lea     rax, [rel out_full]
    mov     [rbx + HGCA_P_O_OUT_PTR], rax
    lea     rax, [rel m_full]
    mov     [rbx + HGCA_P_M_OUT_PTR], rax
    lea     rax, [rel l_full]
    mov     [rbx + HGCA_P_L_OUT_PTR], rax
    mov     dword [rbx + HGCA_P_B], 6
    mov     dword [rbx + HGCA_P_L], 131
    mov     dword [rbx + HGCA_P_Q_STRIDE], 1024
    mov     dword [rbx + HGCA_P_O_STRIDE], 1024
    mov     dword [rbx + HGCA_P_KV_Q8_STRIDE], 256
    mov     dword [rbx + HGCA_P_KV_SC_STRIDE], 16
    mov     dword [rbx + HGCA_P_ATTN_SCALE], 0x3d800000
    mov     dword [rbx + HGCA_P_FLAGS], 0
    mov     rdi, rbx
    call    hgca_attn_q8_0_64_avx2

    ; 2. Two-shard split (L0=65, L1=66) + hgca_lse_merge_avx2!
    lea     rbx, [rel p_s0]
    lea     rax, [rel in_q]
    mov     [rbx + HGCA_P_Q_PTR], rax
    lea     rax, [rel in_kq8]
    mov     [rbx + HGCA_P_K_Q8_PTR], rax
    lea     rax, [rel in_ksc]
    mov     [rbx + HGCA_P_K_SC_PTR], rax
    lea     rax, [rel in_vq8]
    mov     [rbx + HGCA_P_V_Q8_PTR], rax
    lea     rax, [rel in_vsc]
    mov     [rbx + HGCA_P_V_SC_PTR], rax
    lea     rax, [rel out_s0]
    mov     [rbx + HGCA_P_O_OUT_PTR], rax
    lea     rax, [rel m_s0]
    mov     [rbx + HGCA_P_M_OUT_PTR], rax
    lea     rax, [rel l_s0]
    mov     [rbx + HGCA_P_L_OUT_PTR], rax
    mov     dword [rbx + HGCA_P_B], 6
    mov     dword [rbx + HGCA_P_L], 65
    mov     dword [rbx + HGCA_P_Q_STRIDE], 1024
    mov     dword [rbx + HGCA_P_O_STRIDE], 1024
    mov     dword [rbx + HGCA_P_KV_Q8_STRIDE], 256
    mov     dword [rbx + HGCA_P_KV_SC_STRIDE], 16
    mov     dword [rbx + HGCA_P_ATTN_SCALE], 0x3d800000
    mov     dword [rbx + HGCA_P_FLAGS], 0
    mov     rdi, rbx
    call    hgca_attn_q8_0_64_avx2

    lea     rbx, [rel p_s1]
    lea     rax, [rel in_q]
    mov     [rbx + HGCA_P_Q_PTR], rax
    lea     rax, [rel in_kq8 + 65*256]
    mov     [rbx + HGCA_P_K_Q8_PTR], rax
    lea     rax, [rel in_ksc + 65*16]
    mov     [rbx + HGCA_P_K_SC_PTR], rax
    lea     rax, [rel in_vq8 + 65*256]
    mov     [rbx + HGCA_P_V_Q8_PTR], rax
    lea     rax, [rel in_vsc + 65*16]
    mov     [rbx + HGCA_P_V_SC_PTR], rax
    lea     rax, [rel out_s1]
    mov     [rbx + HGCA_P_O_OUT_PTR], rax
    lea     rax, [rel m_s1]
    mov     [rbx + HGCA_P_M_OUT_PTR], rax
    lea     rax, [rel l_s1]
    mov     [rbx + HGCA_P_L_OUT_PTR], rax
    mov     dword [rbx + HGCA_P_B], 6
    mov     dword [rbx + HGCA_P_L], 66
    mov     dword [rbx + HGCA_P_Q_STRIDE], 1024
    mov     dword [rbx + HGCA_P_O_STRIDE], 1024
    mov     dword [rbx + HGCA_P_KV_Q8_STRIDE], 256
    mov     dword [rbx + HGCA_P_KV_SC_STRIDE], 16
    mov     dword [rbx + HGCA_P_ATTN_SCALE], 0x3d800000
    mov     dword [rbx + HGCA_P_FLAGS], 0
    mov     rdi, rbx
    call    hgca_attn_q8_0_64_avx2

    push    qword 6
    lea     rdi, [rel out_s0]
    lea     rsi, [rel m_s0]
    lea     rdx, [rel l_s0]
    lea     rcx, [rel out_s1]
    lea     r8,  [rel m_s1]
    lea     r9,  [rel l_s1]
    call    hgca_lse_merge_avx2
    add     rsp, 8

    lea     rdi, [rel out_full]
    mov     rsi, (6 * 256 * 4)
    call    write_exact
    lea     rdi, [rel out_s0]
    mov     rsi, (6 * 256 * 4)
    call    write_exact

    xor     edi, edi
    mov     eax, 231
    syscall
"""


PAR_HARNESS_ASM = r"""
bits 64
default rel
%include "parallel_batch_runtime.inc"

global _start

section .bss
alignb 64
g_ctx:      resb PCTX_SIZE
g_plan:     resb PPLAN_SIZE
g_slot:     resd 1

section .text
_start:
    lea     rdi, [rel g_ctx]
    mov     esi, 16
    mov     edx, 128
    mov     ecx, 4096
    mov     r8d, 248046
    call    par_batch_init
    test    eax, eax
    jnz     .f1

    ; Spawn 16 slots (all must succeed; 17th must fail PAR_ERR_FULL!)
    xor     r12d, r12d
.sp:
    cmp     r12d, 16
    jae     .sp_full
    lea     rdi, [rel g_ctx]
    mov     esi, -1                             ; fork_parent = -1 (root)
    mov     edx, 64                             ; max_tokens
    mov     rcx, r12                            ; seed
    pxor    xmm0, xmm0                          ; temp = 0.0 (greedy)
    mov     eax, 0x3f800000
    movd    xmm1, eax                           ; top_p = 1.0
    xor     r8d, r8d                            ; top_k = 0
    lea     r9,  [rel g_slot]
    call    par_batch_spawn_slot
    test    eax, eax
    jnz     .f2
    inc     r12d
    jmp     .sp

.sp_full:
    lea     rdi, [rel g_ctx]
    mov     esi, -1
    mov     edx, 64
    xor     ecx, ecx
    pxor    xmm0, xmm0
    mov     eax, 0x3f800000
    movd    xmm1, eax
    xor     r8d, r8d
    lea     r9,  [rel g_slot]
    call    par_batch_spawn_slot
    cmp     eax, PAR_ERR_FULL
    jne     .f3

    ; Build step plan with B=16, K=1 -> B_eff=16, tile_bn=16!
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_plan]
    call    par_batch_build_step_plan
    cmp     eax, 16
    jne     .f4
    cmp     dword [rel g_plan + PPLAN_TILE_BN], 16
    jne     .f5

    ; Set spec_k=2 -> B_eff*K = 32 -> tile_bn MUST upgrade to 32!
    lea     rdi, [rel g_ctx]
    mov     esi, 2
    call    par_batch_set_spec_k
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_plan]
    call    par_batch_build_step_plan
    cmp     dword [rel g_plan + PPLAN_TILE_BN], 32
    jne     .f6

    ; Prune 15 slots (slots 1..15) and reset spec_k=1 -> B_eff=1, tile_bn=1!
    lea     rdi, [rel g_ctx]
    mov     esi, 1
    call    par_batch_set_spec_k
    mov     r12d, 1
.kl:
    cmp     r12d, 16
    jae     .kl_dn
    lea     rdi, [rel g_ctx]
    mov     esi, r12d
    mov     edx, PAR_REASON_VERIFIER_PRUNE
    call    par_batch_kill_slot
    test    eax, eax
    jnz     .f7
    inc     r12d
    jmp     .kl
.kl_dn:
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_plan]
    call    par_batch_build_step_plan
    cmp     eax, 1
    jne     .f8
    cmp     dword [rel g_plan + PPLAN_TILE_BN], 1
    jne     .f9

    xor     edi, edi
    mov     eax, 231
    syscall

.f1: mov edi, 11
     jmp .ex
.f2: mov edi, 12
     jmp .ex
.f3: mov edi, 13
     jmp .ex
.f4: mov edi, 14
     jmp .ex
.f5: mov edi, 15
     jmp .ex
.f6: mov edi, 16
     jmp .ex
.f7: mov edi, 17
     jmp .ex
.f8: mov edi, 18
     jmp .ex
.f9: mov edi, 19
.ex:
     mov eax, 231
     syscall
"""


class PR4RuntimeUnitTests(unittest.TestCase):
    """Real CPU execution tests for PR #4 assemblies and Vision hardening fixes."""

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld") and shutil.which("readelf"),
        "requires nasm, ld, and readelf",
    )
    def test_http_openai_live_tcp_and_sub_16kib_text(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1. Standalone assemble http_openai.inc to assert .text < 16 KiB!
            solo_asm = tdp / "solo_http.asm"
            solo_o = tdp / "solo_http.o"
            solo_asm.write_text('bits 64\ndefault rel\n%include "http_openai.inc"\n', encoding="utf-8")
            subprocess.run(
                [
                    "nasm",
                    "-Werror",
                    "-f",
                    "elf64",
                    f"-I{REPO_ROOT / 'engine/qwen38'}",
                    "-o",
                    str(solo_o),
                    str(solo_asm),
                ],
                check=True,
            )
            sec = subprocess.check_output(["readelf", "-SW", str(solo_o)], text=True)
            m = re.search(r"\.text\s+PROGBITS\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)", sec)
            self.assertIsNotNone(m, sec)
            text_bytes = int(m.group(1), 16)
            self.assertLess(text_bytes, 16384, f"http_openai.inc .text={text_bytes} >= 16384!")

            # 2. Live loopback TCP server verification
            _, exe = _build_nasm_exe(tdp, "test_http", HTTP_HARNESS_ASM)
            proc = subprocess.Popen(
                [str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            try:
                port_line = proc.stdout.readline().strip()
                self.assertTrue(port_line.isdigit(), f"bad bound port: {port_line!r}")
                port = int(port_line)
                base = f"http://127.0.0.1:{port}"
                auth = {"Authorization": "Bearer test-secret-key", "Content-Type": "application/json"}

                # GET /health (open even with API key)
                with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(json.loads(r.read().decode()), {"status": "ok"})

                # Missing API key -> 401
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/v1/models", timeout=5)
                self.assertEqual(ctx.exception.code, 401)

                # Valid API key GET /v1/models
                req = urllib.request.Request(f"{base}/v1/models", headers=auth)
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    jm = json.loads(r.read().decode())
                    self.assertEqual(jm["data"][0]["id"], "voltasm-test-27b")

                # CORS OPTIONS -> 204
                req_opt = urllib.request.Request(f"{base}/v1/chat/completions", method="OPTIONS")
                with urllib.request.urlopen(req_opt, timeout=5) as r:
                    self.assertEqual(r.status, 204)
                    self.assertEqual(r.headers.get("Access-Control-Allow-Origin"), "*")

                # 404 & 405 & 400 malformed JSON
                with self.assertRaises(urllib.error.HTTPError) as c404:
                    urllib.request.urlopen(urllib.request.Request(f"{base}/missing", headers=auth), timeout=5)
                self.assertEqual(c404.exception.code, 404)

                with self.assertRaises(urllib.error.HTTPError) as c405:
                    urllib.request.urlopen(
                        urllib.request.Request(f"{base}/v1/models", method="DELETE", headers=auth),
                        timeout=5,
                    )
                self.assertEqual(c405.exception.code, 405)

                with self.assertRaises(urllib.error.HTTPError) as c400:
                    urllib.request.urlopen(
                        urllib.request.Request(
                            f"{base}/v1/chat/completions", data=b"{not-json", headers=auth, method="POST"
                        ),
                        timeout=5,
                    )
                self.assertEqual(c400.exception.code, 400)

                # Streaming SSE: prefilled <think> -> reasoning_content, content, tool_calls, cached_tokens, [DONE]
                body = json.dumps(
                    {
                        "model": "voltasm-test-27b",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": True},
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                ).encode()
                req_sse = urllib.request.Request(
                    f"{base}/v1/chat/completions", data=body, headers=auth, method="POST"
                )
                reasoning, content, tcs, usage, saw_done = [], [], [], None, False
                with urllib.request.urlopen(req_sse, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    for raw in r:
                        line = raw.decode().strip()
                        if line == "data: [DONE]":
                            saw_done = True
                            break
                        if line.startswith("data: "):
                            obj = json.loads(line[6:])
                            if obj.get("usage"):
                                usage = obj["usage"]
                            for ch in obj.get("choices") or []:
                                d = ch.get("delta") or {}
                                if d.get("reasoning_content"):
                                    reasoning.append(d["reasoning_content"])
                                if d.get("content"):
                                    content.append(d["content"])
                                if d.get("tool_calls"):
                                    tcs.extend(d["tool_calls"])
                self.assertTrue(saw_done)
                self.assertEqual("".join(reasoning), "plan")
                self.assertEqual("".join(content), "Answer: 42")
                self.assertNotIn("<think>", "".join(content))
                self.assertGreaterEqual(len(tcs), 1)
                self.assertEqual(tcs[0]["function"]["name"], "ping")
                self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"x": 1})
                self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 17)

                # Multimodal image_url content array emits "<image>" into rendered prompt
                body_img = json.dumps(
                    {
                        "model": "voltasm-test-27b",
                        "stream": False,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": "data:image/x-portable-pixmap;base64,QQ=="}},
                                    {"type": "text", "text": "read"},
                                ],
                            }
                        ],
                    }
                ).encode()
                req_img = urllib.request.Request(
                    f"{base}/v1/chat/completions", data=body_img, headers=auth, method="POST"
                )
                with urllib.request.urlopen(req_img, timeout=5) as r:
                    jimg = json.loads(r.read().decode())
                    self.assertEqual(jimg["choices"][0]["message"]["content"], "IMG_TAG_OK")
                    self.assertEqual(jimg["usage"]["prompt_tokens_details"]["cached_tokens"], 12)

                # Stop sequence in HDFA_CONTENT must finish with reason="stop" and preserve non-zero usage
                body_stop = json.dumps(
                    {
                        "model": "voltasm-test-27b",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "stop": [":"],
                        "messages": [{"role": "user", "content": "stop test"}],
                    }
                ).encode()
                req_stop = urllib.request.Request(
                    f"{base}/v1/chat/completions", data=body_stop, headers=auth, method="POST"
                )
                stop_content, stop_reason, stop_usage = [], None, None
                with urllib.request.urlopen(req_stop, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    for raw in r:
                        line = raw.decode().strip()
                        if line == "data: [DONE]":
                            break
                        if line.startswith("data: "):
                            obj = json.loads(line[6:])
                            if obj.get("usage"):
                                stop_usage = obj["usage"]
                            for ch in obj.get("choices") or []:
                                d = ch.get("delta") or {}
                                if d.get("content"):
                                    stop_content.append(d["content"])
                                if ch.get("finish_reason"):
                                    stop_reason = ch["finish_reason"]
                self.assertEqual("".join(stop_content), "Answer")
                self.assertEqual(stop_reason, "stop")
                self.assertIsNotNone(stop_usage)
                self.assertGreater(stop_usage["prompt_tokens"], 0)
                self.assertGreater(stop_usage["completion_tokens"], 0)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            self.assertEqual(proc.returncode, 0, f"expected clean SIGTERM rc=0, got {proc.returncode}")

    @unittest.skipUnless(shutil.which("nasm") and shutil.which("ld"), "requires nasm and ld")
    def test_prefix_cache_cow_salt_rope_delta_and_dma_inflight_guard(self):
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_pfx", PFX_HARNESS_ASM)
            res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, f"prefix_cache_x86.inc test failed rc={res.returncode}")

    @unittest.skipUnless(shutil.which("nasm") and shutil.which("ld"), "requires nasm and ld")
    def test_vision_hardening_fix2_sha256_and_fix3_smart_resize(self):
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_vis_fix", VIS_FIX_HARNESS_ASM)
            res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, f"FIX2/FIX3 vision_runtime test failed rc={res.returncode}")

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld") and _cpu_has_avx2_fma(),
        "requires nasm, ld, and AVX2+FMA CPU",
    )
    def test_hgca_avx2_exact_and_lse_merge_parity(self):
        B, L, D = 6, 131, 256
        # Deterministic realistic Q + Q8_0_64 KV with huge RoPE outlier scales (1000.0) in group 0!
        q = [[math.sin((h * 257 + d) * 0.13) * 0.4 for d in range(D)] for h in range(B)]
        kq8 = [[((t * 37 + d * 13) % 251) - 125 for d in range(D)] for t in range(L)]
        vq8 = [[((t * 19 + d * 29) % 241) - 120 for d in range(D)] for t in range(L)]
        ksc = [[(1000.0 if (g == 0 and t % 17 == 0) else 0.015 * (1 + g)) for g in range(4)] for t in range(L)]
        vsc = [[0.02 * (1 + (t + g) % 4) for g in range(4)] for t in range(L)]

        # Python IEEE-754 float64 exact attention reference
        scale = 1.0 / math.sqrt(D)
        ref = []
        for h in range(B):
            scores = []
            for t in range(L):
                dot = 0.0
                for g in range(4):
                    s = ksc[t][g]
                    base_d = g * 64
                    acc = 0.0
                    for i in range(64):
                        acc += q[h][base_d + i] * kq8[t][base_d + i]
                    dot += acc * s
                scores.append(dot * scale)
            m_max = max(scores)
            ws = [math.exp(sc - m_max) for sc in scores]
            l_sum = sum(ws)
            o_row = [0.0] * D
            for t in range(L):
                w = ws[t] / l_sum
                for g in range(4):
                    vs = vsc[t][g] * w
                    base_d = g * 64
                    for i in range(64):
                        o_row[base_d + i] += vs * vq8[t][base_d + i]
            ref.append(o_row)

        payload = bytearray()
        for row in q:
            payload += struct.pack(f"<{D}f", *row)
        for row in kq8:
            payload += struct.pack(f"<{D}b", *row)
        for row in ksc:
            payload += struct.pack("<4f", *row)
        for row in vq8:
            payload += struct.pack(f"<{D}b", *row)
        for row in vsc:
            payload += struct.pack("<4f", *row)

        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_hgca", HGCA_HARNESS_ASM)
            res = subprocess.run([str(exe)], input=bytes(payload), capture_output=True, timeout=15)
            self.assertEqual(res.returncode, 0, f"hgca_avx2 test failed rc={res.returncode}")
            n_floats = B * D
            self.assertEqual(len(res.stdout), 2 * n_floats * 4)
            out_full = struct.unpack(f"<{n_floats}f", res.stdout[: n_floats * 4])
            out_merged = struct.unpack(f"<{n_floats}f", res.stdout[n_floats * 4 :])

        flat_ref = [v for row in ref for v in row]
        max_err_full = max(abs(a - b) for a, b in zip(out_full, flat_ref))
        max_err_merge = max(abs(a - b) for a, b in zip(out_merged, flat_ref))
        self.assertLess(max_err_full, 1e-4, f"HGCA single-pass drift: {max_err_full}")
        self.assertLess(max_err_merge, 1e-4, f"HGCA 2-shard LSE merge drift: {max_err_merge}")

    @unittest.skipUnless(shutil.which("nasm") and shutil.which("ld"), "requires nasm and ld")
    def test_parallel_batch_scheduler_lifecycle_and_tile_bn(self):
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_par", PAR_HARNESS_ASM)
            res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, f"parallel_batch_runtime test failed rc={res.returncode}")

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld") and (REPO_ROOT / "build/syscalls.o").is_file(),
        "requires nasm, ld, and build/syscalls.o",
    )
    def test_serve_runtime_xml_tool_crop_bounds_and_image_json_walk(self):
        # Build a tiny test harness including real http_openai.inc + serve_runtime.inc directly
        # to verify: (1) strict RFC-8259 XML->JSON tool translation, (2) truncated PPM crop bounds
        # safety (no SIGBUS/SIGSEGV) + negative bbox clamping, (3) strict messages[].content[]
        # image_url traversal ignoring tools/extra_body false positives.
        xml_in = (
            "<function=log_release>"
            "<parameter=date>\n2026-12-06\n</parameter>"
            "<parameter=version>1.2.3</parameter>"
            "<parameter=zip>02138</parameter>"
            "<parameter=dash>-</parameter>"
            "<parameter=bad_num1>1.</parameter>"
            "<parameter=bad_num2>1e</parameter>"
            "<parameter=bash>[ -f /tmp/x ]</parameter>"
            "<parameter=braces>{a; b}</parameter>"
            "<parameter=n_int>42</parameter>"
            "<parameter=n_zero>0</parameter>"
            "<parameter=n_flt>-0.5</parameter>"
            "<parameter=n_exp>1e-3</parameter>"
            "<parameter=b_t>true</parameter>"
            "<parameter=b_f>false</parameter>"
            "<parameter=nil>null</parameter>"
            "<parameter=obj>{\"k\":[1,2]}</parameter>"
            "</function>"
        ).encode("utf-8")

        # Build a valid 32x32 P6 PPM with deterministic RGB bytes
        w, h = 32, 32
        rgb = bytes((x * 7 + y * 13 + c * 53) & 0xFF for y in range(h) for x in range(w) for c in range(3))
        valid_ppm = f"P6\n{w} {h}\n255\n".encode("ascii") + rgb
        trunc_ppm = b"P6\n4000 4000\n255\nABC"

        fp_body = json.dumps(
            {
                "model": "qwen",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "fetch",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "image_url": {"type": "string", "url": "https://example.com/nope.ppm"}
                                },
                            },
                        },
                    }
                ],
                "extra_body": {"image_url": "https://example.com/also_nope.ppm"},
                "messages": [{"role": "user", "content": "hello"}],
            }
        ).encode("utf-8")

        mm_ok_body = json.dumps(
            {
                "model": "qwen",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/x-portable-pixmap;base64,"
                                    + base64.b64encode(valid_ppm).decode("ascii"),
                                    "crop_zoom": [-4, -4, 20, 20],
                                },
                            },
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ],
            }
        ).encode("utf-8")

        mm_bad_body = json.dumps(
            {
                "model": "qwen",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/x-portable-pixmap;base64,"
                                    + base64.b64encode(trunc_ppm).decode("ascii"),
                                    "crop_zoom": [0, 0, 2000, 2000],
                                },
                            }
                        ],
                    }
                ],
            }
        ).encode("utf-8")

        def _db_bytes(label, data):
            hexes = ",".join(f"0x{b:02x}" for b in data)
            return f"{label}: db {hexes}\n{label}_len equ $ - {label}\n"

        harness_asm = (
            "bits 64\n"
            "default rel\n"
            '%include "constants.inc"\n'
            '%include "http_openai.inc"\n'
            '%include "serve_runtime.inc"\n'
            "global _start\n"
            "extern sys_mmap_anon, sys_munmap, str_len\n"
            "section .rodata\n"
            "align 8\n"
            "d_1e6: dq 1000000.0\n"
            "t_bbox_trunc: dd 0, 0, 2000, 2000\n"
            "t_bbox_neg:   dd -10, -5, 24, 20\n"
            + _db_bytes("t_xml", xml_in)
            + _db_bytes("t_valid_ppm", valid_ppm)
            + _db_bytes("t_trunc_ppm", trunc_ppm)
            + _db_bytes("t_fp_body", fp_body)
            + _db_bytes("t_mm_ok", mm_ok_body)
            + _db_bytes("t_mm_bad", mm_bad_body)
            + r"""
section .bss
alignb 64
g_ctx: resb 4096
g_max_seq: resd 1
g_kv_q8: resd 1
g_kv_fp16_valid_end: resd 1
g_vis_last_ns: resq 1
cfg_df2_path: resq 1
prompt_buf: resd 16
one_tok: resd 1
df2_vids: resd 16
df2_ttoks: resd 16
g_df2_last_verify_b: resd 1
g_df2_last_mode: resd 1
g_df2_last_k: resd 1
g_df2_last_draft_ns: resq 1
g_df2_last_verify_ns: resq 1
gg_im_end: resd 1
gg_tok_think_open: resd 1
gg_tok_think_close: resd 1
gg_tok_tool_open: resd 1
gg_tok_tool_close: resd 1
g_serve_mode: resd 1
g_pfx_budget_mib: resd 1
g_pfx_active: resd 1
g_pfx_last_restore_ns: resq 1
g_pfx_last_save_ns: resq 1
g_pfx_last_cached_toks: resd 1
g_pfx_last_slot_id: resd 1
g_vis_inited: resd 1
g_vis_mem_ptrs: resq 64
g_vis_mem_lens: resq 64
g_vis_img_paths: resq 64
g_vis_n_images: resd 1
g_loop_active: resd 1
g_loop_req_t_override: resd 1
g_loop_cd_mode: resd 1
g_pfx_last_df2_restored: resd 1
g_df2_ring_synced: resd 1
g_df2_last_prob_n_comm: resd 1
g_sampling_active: resd 1
g_sampler_cfg: resb 32
g_req_rng: resb 16
g_presence_bitset: resb 31040
g_kv_fp4_nope: resd 1

section .text
; Minimal stubs for unused engine externs referenced by serve_runtime.inc
sys_write_str:
sys_print_u64:
sys_clock_ns:
parse_u64:
tok_decode_to_buf:
write_f64_2dp:
q38_pfx_lookup_and_restore:
q38_pfx_save_checkpoint:
q38_pfx_save_checkpoint_async:
q38_pfx_async_fence:
q38_async_kv_poll_hook:
pr7_rng_seed:
pr7_presence_reset:
pr7_presence_mark:
q38_pr4_shutdown:
q38_vision_get_hash_salt:
_vis_mmap_ro:
q38_vision_prepare_images:
q38_vision_encode_all:
q38_vision_setup_mrope:
encode_multimodal_prompt:
gg_encode_prompt:
q38_engine_reset:
q38_sam_reset:
q38_sam_feed_prompt:
q38_sam_step_anchor:
q38_sam_on_step_done:
q38_sam_record_commit:
q38_forward_batch:
q38_df2_ingest_tap_slice:
q38_df2_begin_decode:
q38_df2_step:
q38_df2_commit_meta:
q38_df2_flush:
q38_loop_reset_seq:
q38_loop_reset_seq_empty:
q38_loop_feed_tokens:
q38_loop_ensure_compiled_t:
q38_loop_on_token:
    xor eax, eax
    ret
q38_loop_clip_prefill_chunk:
    mov eax, esi
    ret

q38_vision_clear_request:
    mov dword [rel g_vis_n_images], 0
    ret

write_all:
    ; rdi=ptr, rsi=len
    mov rdx, rsi
    mov rsi, rdi
    mov edi, 1
    mov eax, 1
    syscall
    ret

_start:
    ; 1. srv_translate_tool_call on tricky XML -> write translated JSON to stdout!
    cld
    lea rdi, [rel srv_tc_raw_buf]
    lea rsi, [rel t_xml]
    mov ecx, t_xml_len
    rep movsb
    mov dword [rel srv_tc_raw_len], t_xml_len
    call srv_translate_tool_call
    ; rax=ptr, edx=len
    mov rdi, rax
    mov esi, edx
    call write_all

    ; 2. srv_crop_ppm_mem on truncated PPM MUST return 0 cleanly (no SIGBUS/SIGSEGV!)
    lea rdi, [rel t_trunc_ppm]
    mov esi, t_trunc_ppm_len
    lea rdx, [rel t_bbox_trunc]
    call srv_crop_ppm_mem
    test rax, rax
    jnz .f1

    ; 3. srv_crop_ppm_mem on valid 32x32 PPM with [-10,-5,24,20] -> clamped 24x20 PPM!
    lea rdi, [rel t_valid_ppm]
    mov esi, t_valid_ppm_len
    lea rdx, [rel t_bbox_neg]
    call srv_crop_ppm_mem
    test rax, rax
    jz .f2
    ; Expect "P6\n24 20\n255\n" (13 B) + 24*20*3 (1440 B) = 1453 B
    cmp rdx, 1453
    jne .f3
    mov rdi, rax
    mov rsi, rcx
    call sys_munmap

    ; 4. srv_extract_images_from_body on tools+extra_body false positive MUST return 0!
    lea rdi, [rel t_fp_body]
    mov esi, t_fp_body_len
    call srv_extract_images_from_body
    test eax, eax
    jnz .f4

    ; 5. srv_extract_images_from_body on valid data URI + negative crop_zoom MUST return 1 (20x20 PPM = 1213 B)!
    lea rdi, [rel t_mm_ok]
    mov esi, t_mm_ok_len
    call srv_extract_images_from_body
    cmp eax, 1
    jne .f5
    cmp qword [rel g_vis_mem_lens], 1213
    jne .f6
    call srv_free_req_imgs

    ; 6. srv_extract_images_from_body on truncated PPM + crop_zoom MUST return -1 cleanly!
    lea rdi, [rel t_mm_bad]
    mov esi, t_mm_bad_len
    call srv_extract_images_from_body
    cmp eax, -1
    jne .f7

    xor edi, edi
    mov eax, 231
    syscall
.f1: mov edi, 11
     jmp .ex
.f2: mov edi, 12
     jmp .ex
.f3: mov edi, 13
     jmp .ex
.f4: mov edi, 14
     jmp .ex
.f5: mov edi, 15
     jmp .ex
.f6: mov edi, 16
     jmp .ex
.f7: mov edi, 17
.ex: mov eax, 231
     syscall
"""
        )
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(
                Path(td),
                "test_srv_rt",
                harness_asm,
                extra_objs=(REPO_ROOT / "build/syscalls.o",),
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, f"serve_runtime test failed rc={res.returncode}: {res.stderr}")
            parsed = json.loads(res.stdout)
            self.assertEqual(parsed["name"], "log_release")
            self.assertEqual(
                parsed["arguments"],
                {
                    "date": "2026-12-06",
                    "version": "1.2.3",
                    "zip": "02138",
                    "dash": "-",
                    "bad_num1": "1.",
                    "bad_num2": "1e",
                    "bash": "[ -f /tmp/x ]",
                    "braces": "{a; b}",
                    "n_int": 42,
                    "n_zero": 0,
                    "n_flt": -0.5,
                    "n_exp": 0.001,
                    "b_t": True,
                    "b_f": False,
                    "nil": None,
                    "obj": {"k": [1, 2]},
                },
            )

    @unittest.skipUnless((REPO_ROOT / "voltasm").is_file(), "requires built ./voltasm")
    def test_cli_pr4_flags_and_fix6_removed_vision_resident(self):
        exe = str(REPO_ROOT / "voltasm")
        h = subprocess.run([exe, "--help"], capture_output=True, text=True)
        self.assertEqual(h.returncode, 0)
        for flag in ("--serve", "--prefix-cache", "--batch-max", "--hgca", "--tp-asym"):
            self.assertIn(flag, h.stdout, f"missing {flag} in --help")
        # FIX6: dead --vision-resident flag must be removed!
        self.assertNotIn("--vision-resident", h.stdout)
        # No opaque roadmap labels in CLI --help
        self.assertIsNone(re.search(r"\b(?:Q19|Q2[0-8]|M6[- ]?Lite)\b", h.stdout))

        # Removed/unknown flags & invalid PR #4 bounds must fail closed in CLI parser (Usage: + rc=1)
        for bad in (
            ["-m", "fake", "--vision-resident"],
            ["-m", "fake", "--bogus-flag"],
            ["-m", "fake", "--batch-max", "0"],
            ["-m", "fake", "--batch-max", "17"],
            ["-m", "fake", "--tp-asym", "bogus"],
            ["-m", "fake", "--prefix-cache", "0"],
            ["-m", "fake", "--hgca-threads", "0"],
            ["-m", "fake", "--max-body-mb", "0"],
        ):
            r = subprocess.run([exe, *bad], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, f"expected rc=1 for {bad}, got {r.returncode}")
            self.assertIn("Usage: voltasm", r.stdout, f"CLI parser did not reject {bad}: {r.stdout!r}")


if __name__ == "__main__":
    unittest.main()
