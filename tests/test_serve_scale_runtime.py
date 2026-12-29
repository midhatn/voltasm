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

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld"),
        "requires nasm and ld",
    )
    def test_http_openai_enable_thinking_prefill_and_dfa(self):
        """Verify enable_thinking false/true/omitted, start_in_think, --no-prefill-think, --no-think-dfa."""
        import http.client

        # Confirm exact byte-for-byte parity with tokenizer_gguf.asm empty think block.
        tok_gguf_src = (REPO_ROOT / "engine/runtime/tokenizer_gguf.asm").read_text(encoding="utf-8")
        http_src = (REPO_ROOT / "engine/qwen38/http_openai.inc").read_text(encoding="utf-8")
        self.assertIn('think: db "<think>",10,10,"</think>",10,10,0', tok_gguf_src)
        self.assertIn('s_think_empty:          db "<think>", 10, 10, "</think>", 10, 10, 0', http_src)

        think_asm = r"""
bits 64
default rel
%include "http_openai.inc"

section .rodata
s_model_id: db "voltasm-test-27b", 0
tok_100:    db "plan"
tok_101:    db "Answer: 42"
tok_open:   db "<think>"
tok_close:  db "</think>"

section .bss
align 16
g_cfg:      resb HCFG_SIZE
g_srv:      resb HSRV_SIZE
g_req:      resb HREQ_SIZE
g_ev:       resb HTOK_SIZE
g_port_buf: resb 32
g_hdr_rec:  resd 3

section .text
global _start

my_detok:
    cmp     edi, 100
    je      .t100
    cmp     edi, 101
    je      .t101
    cmp     edi, HTTP_TOK_THINK_OPEN_DEF
    je      .top
    cmp     edi, HTTP_TOK_THINK_CLOSE_DEF
    je      .tcl
    xor     eax, eax
    ret
.t100:
    lea     r8, [rel tok_100]
    mov     r9d, 4
    jmp     .cp
.t101:
    lea     r8, [rel tok_101]
    mov     r9d, 10
    jmp     .cp
.top:
    lea     r8, [rel tok_open]
    mov     r9d, 7
    jmp     .cp
.tcl:
    lea     r8, [rel tok_close]
    mov     r9d, 8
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

push_tok:
    lea     rax, [rel g_ev]
    mov     r8d, [rel g_req + HREQ_CONN_IDX]
    mov     [rax + HTOK_CONN_IDX], r8d
    mov     r8d, [rel g_req + HREQ_CONN_GEN]
    mov     [rax + HTOK_CONN_GEN], r8d
    mov     [rax + HTOK_TOKEN_ID], edi
    mov     [rax + HTOK_FLAGS], esi
    mov     dword [rax + HTOK_PROMPT_TOKS], 16
    mov     dword [rax + HTOK_COMPL_TOKS], 3
    mov     dword [rax + HTOK_CACHED_TOKS], 0
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_srv]
    mov     rsi, rax
    jmp     http_server_push_token

has_spont:
    cmp     rsi, 5
    jb      .no
    sub     rsi, 4
    xor     ecx, ecx
.lp:
    cmp     rcx, rsi
    jae     .no
    cmp     dword [rdi + rcx], 0x4e4f5053   ; "SPON"
    jne     .nx
    cmp     byte [rdi + rcx + 4], 'T'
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

write_fd2:
    ; rdi = buf, rsi = len
    mov     r12, rdi
    mov     r13, rsi
.wl:
    test    r13, r13
    jz      .wd
    mov     eax, SYS_write
    mov     edi, 2
    mov     rsi, r12
    mov     rdx, r13
    syscall
    test    rax, rax
    jle     .wd
    add     r12, rax
    sub     r13, rax
    jmp     .wl
.wd:
    ret

_start:
    mov     r14d, HTTP_CFG_INSTALL_SIGNALS
    cmp     qword [rsp], 2
    jb      .cfg_done
    mov     rax, [rsp + 16]
    movzx   ecx, byte [rax]
    test    cl, 1                           ; '1' or '3' enables prefill_think
    jz      .chk_ndfa
    or      r14d, HTTP_CFG_PREFILL_THINK
.chk_ndfa:
    test    cl, 2                           ; '2' or '3' disables think DFA
    jz      .cfg_done
    or      r14d, HTTP_CFG_DISABLE_THINK_DFA
.cfg_done:
    and     rsp, -16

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
    mov     [rbx + HCFG_FLAGS], r14d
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

    ; Print ephemeral bound port + '\n' to stdout
    movzx   eax, word [rel g_srv + HSRV_BOUND_PORT]
    lea     rdi, [rel g_port_buf + 24]
    mov     byte [rdi], 10
    mov     r8d, 10
.pd:
    dec     rdi
    xor     edx, edx
    div     r8d
    add     dl, '0'
    mov     [rdi], dl
    test    eax, eax
    jnz     .pd
    lea     rdx, [rel g_port_buf + 25]
    sub     rdx, rdi
    mov     rsi, rdi
    mov     edi, 1
    mov     eax, SYS_write
    syscall

.loop:
    cmp     dword [rel g_srv + HSRV_STOP_FLAG], 0
    jne     .done
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .done
    lea     rdi, [rel g_srv]
    mov     esi, 10
    call    http_server_poll_once

    lea     rdi, [rel g_srv]
    lea     rsi, [rel g_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .loop

    ; Record (hreq_flags, prompt_len, trailing_nul_byte) + exact prompt bytes to stderr
    mov     r15, [rel g_req + HREQ_PROMPT_PTR]
    mov     rbp, [rel g_req + HREQ_PROMPT_LEN]
    mov     eax, [rel g_req + HREQ_FLAGS]
    mov     [rel g_hdr_rec + 0], eax
    mov     [rel g_hdr_rec + 4], ebp
    movzx   eax, byte [r15 + rbp]
    mov     [rel g_hdr_rec + 8], eax
    lea     rdi, [rel g_hdr_rec]
    mov     esi, 12
    call    write_fd2
    mov     rdi, r15
    mov     rsi, rbp
    call    write_fd2

    mov     rdi, r15
    mov     rsi, rbp
    call    has_spont
    test    eax, eax
    jz      .emit_std
    mov     edi, HTTP_TOK_THINK_OPEN_DEF
    xor     esi, esi
    call    push_tok
.emit_std:
    mov     edi, 100
    xor     esi, esi
    call    push_tok
    mov     edi, HTTP_TOK_THINK_CLOSE_DEF
    xor     esi, esi
    call    push_tok
    mov     edi, 101
    xor     esi, esi
    call    push_tok
    xor     edi, edi
    mov     esi, (HTTP_TOK_DONE | HTTP_TOK_FINISH_STOP)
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

        def _read_exact(stream, n):
            buf = bytearray()
            while len(buf) < n:
                chunk = stream.read(n - len(buf))
                if not chunk:
                    raise EOFError(f"short stderr read: got {len(buf)}/{n}")
                buf.extend(chunk)
            return bytes(buf)

        def _read_rec(proc):
            flags, plen, nul = struct.unpack("<III", _read_exact(proc.stderr, 12))
            prompt = _read_exact(proc.stderr, plen).decode("utf-8")
            self.assertEqual(nul, 0, "rendered prompt must be NUL-terminated")
            return flags, prompt

        def _parse_sse_bytes(raw):
            reas, cont, fin = [], [], None
            saw_done = False
            for line in raw.decode("utf-8").splitlines():
                line = line.strip()
                if line == "data: [DONE]":
                    saw_done = True
                    break
                if line.startswith("data: "):
                    obj = json.loads(line[6:])
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        if d.get("reasoning_content"):
                            reas.append(d["reasoning_content"])
                        if d.get("content"):
                            cont.append(d["content"])
                        if ch.get("finish_reason") is not None:
                            fin = ch["finish_reason"]
            self.assertTrue(saw_done, f"missing [DONE] in SSE: {raw!r}")
            return "".join(reas), "".join(cont), fin

        def _post(conn, path, payload):
            raw_body = json.dumps(payload).encode("utf-8")
            conn.request("POST", path, body=raw_body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            self.assertEqual(resp.status, 200, f"{path} failed {resp.status}: {data!r}")
            return data

        pref_flag = 1 << 8  # HTTP_REQF_PREFILLED_THINK
        base_hi = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        want_open = base_hi + "<think>\n"
        want_empty = base_hi + "<think>\n\n</think>\n\n"

        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_http_think", think_asm)

            def _run_mode(mode_char, fn):
                proc = subprocess.Popen(
                    [str(exe), mode_char],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                try:
                    port_line = proc.stdout.readline().decode("ascii").strip()
                    self.assertTrue(port_line.isdigit(), f"bad bound port: {port_line!r}")
                    fn(int(port_line), proc)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    proc.stdout.close()
                    proc.stderr.close()
                self.assertEqual(proc.returncode, 0, f"mode {mode_char} rc={proc.returncode}")

            # Mode 1: default --prefill-think, think DFA enabled
            def _check_prefill_on(port, proc):
                def _one(path, payload):
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        return _post(c, path, payload), _read_rec(proc)
                    finally:
                        c.close()

                # Top-level enable_thinking: false (SSE streaming) -> empty closed block + HDFA_CONTENT
                raw, (flags, prompt) = _one(
                    "/v1/chat/completions",
                    {"stream": True, "enable_thinking": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(prompt, want_empty)
                self.assertEqual(flags & pref_flag, 0)
                reas, cont, fin = _parse_sse_bytes(raw)
                self.assertEqual(reas, "")
                self.assertEqual(cont, "planAnswer: 42")
                self.assertEqual(fin, "stop")

                # Nested chat_template_kwargs.enable_thinking: false (non-streaming JSON)
                raw, (flags, prompt) = _one(
                    "/v1/chat/completions",
                    {
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(prompt, want_empty)
                self.assertEqual(flags & pref_flag, 0)
                msg = json.loads(raw.decode("utf-8"))["choices"][0]["message"]
                self.assertNotIn("reasoning_content", msg)
                self.assertEqual(msg["content"], "planAnswer: 42")

                # Shared alias start_in_think: false
                raw, (flags, prompt) = _one(
                    "/v1/chat/completions",
                    {"stream": True, "start_in_think": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(prompt, want_empty)
                self.assertEqual(flags & pref_flag, 0)
                reas, cont, _ = _parse_sse_bytes(raw)
                self.assertEqual((reas, cont), ("", "planAnswer: 42"))

                # Stop sequence triggers immediately in HDFA_CONTENT when enable_thinking: false
                raw, (flags, prompt) = _one(
                    "/v1/chat/completions",
                    {
                        "stream": True,
                        "enable_thinking": False,
                        "stop": [":"],
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(prompt, want_empty)
                self.assertEqual(flags & pref_flag, 0)
                reas, cont, fin = _parse_sse_bytes(raw)
                self.assertEqual((reas, cont, fin), ("", "planAnswer", "stop"))

                # Spontaneous <think> emitted after empty block still splits via DFA cleanly
                raw, (flags, prompt) = _one(
                    "/v1/chat/completions",
                    {"stream": True, "enable_thinking": False, "messages": [{"role": "user", "content": "SPONT"}]},
                )
                self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
                self.assertEqual(flags & pref_flag, 0)
                reas, cont, _ = _parse_sse_bytes(raw)
                self.assertEqual((reas, cont), ("plan", "Answer: 42"))

                # enable_thinking: true / nested true / omitted / null -> open <think>\n + HDFA_THINK
                for extra in (
                    {"enable_thinking": True},
                    {"chat_template_kwargs": {"enable_thinking": True}},
                    {},
                    {"enable_thinking": None},
                ):
                    body = {"stream": True, "messages": [{"role": "user", "content": "hi"}], **extra}
                    raw, (flags, prompt) = _one("/v1/chat/completions", body)
                    self.assertEqual(prompt, want_open, f"extra={extra}")
                    self.assertEqual(flags & pref_flag, pref_flag, f"extra={extra}")
                    reas, cont, _ = _parse_sse_bytes(raw)
                    self.assertEqual((reas, cont), ("plan", "Answer: 42"), f"extra={extra}")

                # POST /v1/completions with enable_thinking: false must NEVER mutate raw prompt
                for raw_prompt in ("raw text", "hi <think>\n"):
                    _, (flags, prompt) = _one(
                        "/v1/completions",
                        {"stream": False, "enable_thinking": False, "prompt": raw_prompt},
                    )
                    self.assertEqual(prompt, raw_prompt)
                    self.assertEqual(flags & pref_flag, 0)

                # Keep-alive socket: true -> false resets HC_THINK_STATE back to HDFA_CONTENT
                ka = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    r1 = _post(
                        ka,
                        "/v1/chat/completions",
                        {"stream": False, "enable_thinking": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    f1, p1 = _read_rec(proc)
                    self.assertEqual(p1, want_open)
                    self.assertEqual(f1 & pref_flag, pref_flag)
                    m1 = json.loads(r1.decode("utf-8"))["choices"][0]["message"]
                    self.assertEqual((m1.get("reasoning_content"), m1["content"]), ("plan", "Answer: 42"))

                    r2 = _post(
                        ka,
                        "/v1/chat/completions",
                        {"stream": True, "enable_thinking": False, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    f2, p2 = _read_rec(proc)
                    self.assertEqual(p2, want_empty)
                    self.assertEqual(f2 & pref_flag, 0)
                    self.assertEqual(_parse_sse_bytes(r2)[:2], ("", "planAnswer: 42"))
                finally:
                    ka.close()

            # Mode 0: --no-prefill-think
            def _check_prefill_off(port, proc):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    raw = _post(c, "/v1/chat/completions", {"stream": True, "messages": [{"role": "user", "content": "hi"}]})
                    flags, prompt = _read_rec(proc)
                    self.assertEqual(prompt, base_hi)
                    self.assertEqual(flags & pref_flag, 0)
                    self.assertEqual(_parse_sse_bytes(raw)[:2], ("", "planAnswer: 42"))

                    raw = _post(
                        c,
                        "/v1/chat/completions",
                        {"stream": True, "enable_thinking": False, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    flags, prompt = _read_rec(proc)
                    self.assertEqual(prompt, want_empty)
                    self.assertEqual(flags & pref_flag, 0)
                    self.assertEqual(_parse_sse_bytes(raw)[:2], ("", "planAnswer: 42"))

                    raw = _post(
                        c,
                        "/v1/chat/completions",
                        {"stream": True, "enable_thinking": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    flags, prompt = _read_rec(proc)
                    self.assertEqual(prompt, want_open)
                    self.assertEqual(flags & pref_flag, pref_flag)
                    self.assertEqual(_parse_sse_bytes(raw)[:2], ("plan", "Answer: 42"))
                finally:
                    c.close()

            # Mode 3: --prefill-think --no-think-dfa
            def _check_no_think_dfa(port, proc):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    raw = _post(
                        c,
                        "/v1/chat/completions",
                        {"stream": True, "enable_thinking": False, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    flags, prompt = _read_rec(proc)
                    self.assertEqual(prompt, want_empty)
                    self.assertEqual(flags & pref_flag, 0)
                    self.assertEqual(_parse_sse_bytes(raw)[:2], ("", "plan</think>Answer: 42"))

                    raw = _post(
                        c,
                        "/v1/chat/completions",
                        {"stream": True, "enable_thinking": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    flags, prompt = _read_rec(proc)
                    self.assertEqual(prompt, want_open)
                    self.assertEqual(flags & pref_flag, pref_flag)
                    self.assertEqual(_parse_sse_bytes(raw)[:2], ("", "plan</think>Answer: 42"))
                finally:
                    c.close()

            _run_mode("1", _check_prefill_on)
            _run_mode("0", _check_prefill_off)
            _run_mode("3", _check_no_think_dfa)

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
g_gpu_poisoned: resd 1
g_pc_evict_only: resd 1
g_pc_min_tokens: resd 1
g_vis_rope_delta: resd 1
g_tp1_mode: resd 1

section .text
; Minimal stubs for unused engine externs referenced by serve_runtime.inc
sys_write_str:
sys_print_u64:
sys_clock_ns:
parse_u64:
tok_decode_to_buf:
write_f64_2dp:
q38_pfx_lookup_and_restore:
q38_pfx_peek_longest:
q38_pfx_save_checkpoint:
q38_pfx_save_checkpoint_async:
q38_pfx_async_fence:
q38_async_kv_poll_hook:
pc_evict_policy_should_dump:
http_format_ctx_over_budget_resp:
coal_common_prefix_len:
coal_init:
coal_begin_prefill:
coal_advance_prefill:
coal_push_ready:
coal_pop_ready:
coal_try_hold:
coal_next_ckpt:
coal_on_ckpt_saved:
coal_poll_holds:
coal_end_prefill:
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
        for flag in ("--serve", "--prefix-cache", "--batch-max", "--hgca", "--tp-asym", "--bench-v100"):
            self.assertIn(flag, h.stdout, f"missing {flag} in --help")
        # Legacy --bench-pr7 remains accepted as a silent backward-compatible alias (hidden from --help)
        self.assertNotIn("--bench-pr7", h.stdout)
        for bench_flag in ("--bench-v100", "--bench-pr7"):
            r_b = subprocess.run([exe, "-m", "/nonexistent_voltasm_model.gguf", bench_flag], capture_output=True, text=True)
            self.assertNotIn("Usage: voltasm", r_b.stdout, f"CLI parser rejected valid flag {bench_flag}: {r_b.stdout!r}")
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

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld") and (REPO_ROOT / "build/nvrm.o").is_file(),
        "requires nasm, ld, and build/nvrm.o",
    )
    def test_gpu_poison_sticky_flag_and_http_503_fail_closed(self):
        # Links real build/nvrm.o + http_openai.inc to verify:
        #   1. gpu_wait_u64 real timeout returns -1 and atomically latches g_gpu_poisoned = 1.
        #   2. Subsequent gpu_wait_u64, gpu_dma_copy, gpu_submit_compute, gpu_submit_copy
        #      immediately fail-closed (no 3s spin, no NULL g_active_gpu dereference).
        #   3. HTTP server returns 200 on /health and "overload" 503 on HTTP_TOK_ERROR before
        #      poisoning; once poisoned, /health, /v1/chat/completions, and /v1/completions
        #      all return HTTP 503 with the exact server_error JSON body.
        poison_asm = r"""
bits 64
default rel
%include "http_openai.inc"

global _start
extern g_gpu_poisoned, gpu_wait_u64, gpu_dma_copy, gpu_submit_compute, gpu_submit_copy

section .rodata
s_model_id: db "voltasm-poison-test", 0

section .bss
alignb 64
g_cfg:      resb HCFG_SIZE
g_srv:      resb HSRV_SIZE
g_req:      resb HREQ_SIZE
g_ev:       resb HTOK_SIZE
g_port_buf: resb 32
alignb 8
g_sem:      resq 1
g_req_num:  resd 1

section .text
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
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .die
    lea     rbx, [rel g_cfg]
    mov     dword [rbx + HCFG_BIND_IPV4_BE], HTTP_LOOPBACK_BE
    mov     word  [rbx + HCFG_PORT], 0
    mov     word  [rbx + HCFG_MAX_CONNS], 8
    mov     qword [rbx + HCFG_MAX_BODY_BYTES], 65536
    mov     dword [rbx + HCFG_HDR_TIMEOUT_MS], 5000
    mov     dword [rbx + HCFG_BODY_TIMEOUT_MS], 5000
    lea     rax, [rel s_model_id]
    mov     [rbx + HCFG_MODEL_ID_PTR], rax
    mov     dword [rbx + HCFG_MODEL_ID_LEN], 19
    mov     dword [rbx + HCFG_FLAGS], HTTP_CFG_INSTALL_SIGNALS

    lea     rdi, [rel g_srv]
    mov     rsi, rbx
    call    http_server_init
    test    rax, rax
    js      .die

    movzx   eax, word [rel g_srv + HSRV_BOUND_PORT]
    call    print_u32_nl

.loop:
    mov     eax, [rel g_gpu_poisoned]
    or      [rel g_srv + HSRV_POISONED], eax
    cmp     qword [rel http_sig_stop_flag], 0
    jne     .done
    lea     rdi, [rel g_srv]
    mov     esi, 10
    call    http_server_poll_once
    lea     rdi, [rel g_srv]
    lea     rsi, [rel g_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .loop

    inc     dword [rel g_req_num]
    cmp     dword [rel g_req_num], 1
    je      .send_err                           ; req #1: transient non-poisoned 503

    ; req #2: trigger real gpu_wait_u64 timeout -> sets sticky g_gpu_poisoned = 1!
    mov     qword [rel g_sem], 0
    lea     rdi, [rel g_sem]
    mov     esi, 1
    call    gpu_wait_u64
    cmp     rax, -1
    jne     .die
    cmp     dword [rel g_gpu_poisoned], 1
    jne     .die

    ; Verify immediate fail-closed returns with NULL g_active_gpu (must NOT fault or spin!)
    lea     rdi, [rel g_sem]
    mov     esi, 1
    call    gpu_wait_u64
    cmp     rax, -1
    jne     .die
    xor     edi, edi
    xor     esi, esi
    mov     edx, 64
    call    gpu_dma_copy
    cmp     rax, -1
    jne     .die
    xor     edi, edi
    mov     esi, 8
    call    gpu_submit_compute
    xor     edi, edi
    mov     esi, 8
    call    gpu_submit_copy

    mov     eax, [rel g_gpu_poisoned]
    or      [rel g_srv + HSRV_POISONED], eax

.send_err:
    lea     rax, [rel g_ev]
    mov     ecx, [rel g_req + HREQ_CONN_IDX]
    mov     [rax + HTOK_CONN_IDX], ecx
    mov     ecx, [rel g_req + HREQ_CONN_GEN]
    mov     [rax + HTOK_CONN_GEN], ecx
    mov     dword [rax + HTOK_TOKEN_ID], 0
    mov     dword [rax + HTOK_FLAGS], HTTP_TOK_ERROR
    mov     dword [rax + HTOK_TEXT_LEN], 0
    lea     rdi, [rel g_srv]
    mov     rsi, rax
    call    http_server_push_token
    lea     rdi, [rel g_srv]
    xor     esi, esi
    call    http_server_poll_once
    jmp     .loop

.done:
    lea     rdi, [rel g_srv]
    call    http_server_destroy
    xor     edi, edi
    mov     eax, 231
    syscall
.die:
    mov     edi, 9
    mov     eax, 231
    syscall
"""
        expected_poison = {
            "error": {
                "message": "GPU wait timed out; server is poisoned and requires restart",
                "type": "server_error",
            }
        }
        hdrs = {"Content-Type": "application/json"}
        chat_body = json.dumps(
            {"model": "voltasm-poison-test", "messages": [{"role": "user", "content": "hi"}]}
        ).encode()
        cmpl_body = json.dumps({"model": "voltasm-poison-test", "prompt": "hi"}).encode()
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(
                Path(td), "test_poison", poison_asm, extra_objs=(REPO_ROOT / "build/nvrm.o",)
            )
            proc = subprocess.Popen(
                [str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            try:
                port = int(proc.stdout.readline().strip())
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(json.loads(r.read().decode()), {"status": "ok"})

                # Req #1: non-poisoned HTTP_TOK_ERROR -> generic overload 503
                with self.assertRaises(urllib.error.HTTPError) as c1:
                    urllib.request.urlopen(
                        urllib.request.Request(f"{base}/v1/chat/completions", data=chat_body, headers=hdrs, method="POST"),
                        timeout=5,
                    )
                try:
                    self.assertEqual(c1.exception.code, 503)
                    self.assertEqual(json.loads(c1.exception.read().decode())["error"]["type"], "overload")
                finally:
                    c1.exception.close()

                # Req #2: real 3s GPU timeout -> poisons server & returns exact server_error 503
                with self.assertRaises(urllib.error.HTTPError) as c2:
                    urllib.request.urlopen(
                        urllib.request.Request(f"{base}/v1/chat/completions", data=chat_body, headers=hdrs, method="POST"),
                        timeout=10,
                    )
                try:
                    self.assertEqual(c2.exception.code, 503)
                    self.assertEqual(json.loads(c2.exception.read().decode()), expected_poison)
                finally:
                    c2.exception.close()

                # Subsequent /health, /v1/chat/completions, /v1/completions MUST fail-closed immediately (<1s)!
                t0 = time.monotonic()
                with self.assertRaises(urllib.error.HTTPError) as ch:
                    urllib.request.urlopen(f"{base}/health", timeout=5)
                try:
                    self.assertEqual(ch.exception.code, 503)
                    self.assertEqual(json.loads(ch.exception.read().decode()), expected_poison)
                finally:
                    ch.exception.close()

                for ep, payload in (
                    ("/v1/chat/completions", chat_body),
                    ("/v1/completions", cmpl_body),
                ):
                    with self.assertRaises(urllib.error.HTTPError) as ce:
                        urllib.request.urlopen(
                            urllib.request.Request(f"{base}{ep}", data=payload, headers=hdrs, method="POST"),
                            timeout=5,
                        )
                    try:
                        self.assertEqual(ce.exception.code, 503)
                        self.assertEqual(json.loads(ce.exception.read().decode()), expected_poison)
                    finally:
                        ce.exception.close()
                self.assertLess(time.monotonic() - t0, 1.5, "poisoned server should fail closed immediately")
            finally:
                proc.terminate()
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=5)
                err_txt = proc.stderr.read()
                proc.stdout.close()
                proc.stderr.close()
            self.assertEqual(rc, 0, f"poison harness exited {rc}: {err_txt}")

    @unittest.skipUnless(shutil.which("nasm") and shutil.which("ld"), "requires nasm and ld")
    def test_vision_loader_metadata_shape_and_per_slot_completeness(self):
        # Exercises real vision_runtime.inc on synthetic GGUF & safetensors fixtures:
        #   - clip.vision.* GGUF metadata mismatch rejection (all 8 geometry keys + INT32)
        #   - exact tensor shape checks in BOTH GGUF ([in,out]) and safetensors ([out,in])
        #   - missing / duplicate safetensors "shape" rejection & exact byte-length enforcement
        #   - duplicate tensor rejection (same-file GGUF & cross-shard safetensors)
        #   - vis_weights_is_complete per-slot bitmask check against spoofed total counts
        def _gg_str(s):
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def _make_gguf(path, kvs, tensors):
            buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
            for k, vtype, val in kvs:
                buf.extend(_gg_str(k))
                buf.extend(struct.pack("<I", vtype))
                buf.extend(struct.pack("<I" if vtype == 4 else "<i", val))
            rel = 0
            blobs = []
            for name, dims, ggml_type, raw_bytes in tensors:
                buf.extend(_gg_str(name))
                buf.extend(struct.pack("<I", len(dims)))
                for d in dims:
                    buf.extend(struct.pack("<Q", d))
                buf.extend(struct.pack("<IQ", ggml_type, rel))
                blobs.append(raw_bytes)
                rel += len(raw_bytes)
            pad = (-len(buf)) & 31
            buf.extend(b"\0" * pad)
            for b in blobs:
                buf.extend(b)
            path.write_bytes(bytes(buf))

        def _make_st(path, header_json_bytes, data_bytes):
            path.write_bytes(struct.pack("<Q", len(header_json_bytes)) + header_json_bytes + data_bytes)

        loader_asm = r"""
bits 64
default rel
%include "vision_runtime.inc"

global _start

section .bss
alignb 64
g_w: resb VW_SIZE

section .text
; Usage:
;   exe gguf <path>           -> exits (rc & 0xff)  (0=OK, 250=-6 MISMATCH, 253=-3 FORMAT, 252=-4 BOUNDS)
;   exe st   <path> [path2]   -> loads 1 or 2 shards into same VisWeights; exits (rc & 0xff)
;   exe complete              -> runs per-slot completeness unit checks; exits 0 on pass
_start:
    mov     r12, [rsp]                  ; argc
    cmp     r12, 2
    jb      .bad_arg
    mov     r13, [rsp + 16]             ; argv[1]
    cmp     byte [r13], 'g'
    je      .mode_gguf
    cmp     byte [r13], 's'
    je      .mode_st
    cmp     byte [r13], 'c'
    je      .mode_complete
.bad_arg:
    mov     edi, 99
    mov     eax, 231
    syscall

.mode_gguf:
    cmp     r12, 3
    jb      .bad_arg
    lea     rdi, [rel g_w]
    mov     rsi, [rsp + 24]
    xor     edx, edx
    call    vis_load_mmproj_gguf
    mov     r14d, eax
    test    r14d, r14d
    jnz     .exit_rc
    ; Single-tensor valid partial GGUF must set blk_masks[0]=1 and NOT report complete
    cmp     word [rel g_w + VW_BLK_MASKS], 1
    jne     .fail_mask
    lea     rdi, [rel g_w]
    call    vis_weights_is_complete
    test    eax, eax
    jnz     .fail_mask
    jmp     .exit_rc

.mode_st:
    cmp     r12, 3
    jb      .bad_arg
    lea     rdi, [rel g_w]
    mov     rsi, [rsp + 24]
    xor     edx, edx
    call    vis_load_safetensors_file
    mov     r14d, eax
    test    r14d, r14d
    jnz     .exit_rc
    cmp     r12, 4
    jb      .st_chk_partial
    lea     rdi, [rel g_w]
    mov     rsi, [rsp + 32]
    xor     edx, edx
    call    vis_load_safetensors_file
    mov     r14d, eax
    jmp     .exit_rc
.st_chk_partial:
    cmp     word [rel g_w + VW_BLK_MASKS], 1
    jne     .fail_mask
    lea     rdi, [rel g_w]
    call    vis_weights_is_complete
    test    eax, eax
    jnz     .fail_mask
    jmp     .exit_rc

.mode_complete:
    ; 1. Valid complete table (333 tensors: 9 mandatory global slots + patch_folded + 27*12 blocks)
    lea     rbx, [rel g_w]
    mov     dword [rbx + VW_TENSORS_LOADED], 333
    mov     dword [rbx + VW_BLOCKS_MASK], 0x07ffffff
    mov     dword [rbx + VW_GLOBAL_MASK], VIS_GLOBAL_MAND_MASK
    mov     dword [rbx + VW_PATCH_FOLDED], 1
    xor     ecx, ecx
.fill_blk:
    cmp     ecx, VIS_NUM_BLOCKS
    jae     .chk1
    mov     word [rbx + VW_BLK_MASKS + rcx*2], VIS_BLK_ALL_MASK
    inc     ecx
    jmp     .fill_blk
.chk1:
    mov     rdi, rbx
    call    vis_weights_is_complete
    cmp     eax, 1
    jne     .fail_c1

    ; 2. Split GGUF table (also sets VIS_GM_PATCH_W1, count=334) -> still complete!
    or      dword [rbx + VW_GLOBAL_MASK], VIS_GM_PATCH_W1
    mov     dword [rbx + VW_TENSORS_LOADED], 334
    mov     rdi, rbx
    call    vis_weights_is_complete
    cmp     eax, 1
    jne     .fail_c2

    ; 3. Spoofed count=334 & blocks_seen_mask=0x07ffffff, missing 1 block tensor (blk 13 bit 0) -> 0!
    mov     word [rbx + VW_BLK_MASKS + 13*2], (VIS_BLK_ALL_MASK ^ 1)
    mov     rdi, rbx
    call    vis_weights_is_complete
    test    eax, eax
    jnz     .fail_c3
    mov     word [rbx + VW_BLK_MASKS + 13*2], VIS_BLK_ALL_MASK

    ; 4. Spoofed count=334 & all blk_masks set, missing 1 mandatory global slot (MRG_FC2_B) -> 0!
    and     dword [rbx + VW_GLOBAL_MASK], ~VIS_GM_MRG_FC2_B
    mov     rdi, rbx
    call    vis_weights_is_complete
    test    eax, eax
    jnz     .fail_c4
    or      dword [rbx + VW_GLOBAL_MASK], VIS_GM_MRG_FC2_B

    ; 5. Spoofed count=333 & all masks set, patch_folded=0 (4D split GGUF missing weight.1) -> 0!
    mov     dword [rbx + VW_PATCH_FOLDED], 0
    mov     rdi, rbx
    call    vis_weights_is_complete
    test    eax, eax
    jnz     .fail_c5

    xor     r14d, r14d
.exit_rc:
    lea     rdi, [rel g_w]
    call    vis_weights_close
    movzx   edi, r14b
    mov     eax, 231
    syscall
.fail_mask: mov r14d, 70
            jmp .exit_rc
.fail_c1:   mov r14d, 71
            jmp .exit_rc
.fail_c2:   mov r14d, 72
            jmp .exit_rc
.fail_c3:   mov r14d, 73
            jmp .exit_rc
.fail_c4:   mov r14d, 74
            jmp .exit_rc
.fail_c5:   mov r14d, 75
            jmp .exit_rc
"""
        VIS_ERR_FORMAT = (-3) & 0xFF
        VIS_ERR_BOUNDS = (-4) & 0xFF
        VIS_ERR_MISMATCH = (-6) & 0xFF

        good_kvs = [
            ("clip.vision.block_count", 4, 27),
            ("clip.vision.embedding_length", 4, 1152),
            ("clip.vision.feed_forward_length", 4, 4304),
            ("clip.vision.projection_dim", 4, 5120),
            ("clip.vision.attention.head_count", 4, 16),
            ("clip.vision.patch_size", 4, 16),
            ("clip.vision.spatial_merge_size", 4, 2),
            ("clip.vision.image_size", 4, 768),
        ]
        f32_1152 = b"\0" * (1152 * 4)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _, exe = _build_nasm_exe(tdp, "test_vis_loader", loader_asm)

            def _run(*args):
                return subprocess.run([str(exe), *args], capture_output=True, timeout=10).returncode

            # Valid GGUF with all 8 matching clip.vision.* keys + 1 valid tensor
            p_ok = tdp / "ok.gguf"
            _make_gguf(p_ok, good_kvs, [("v.blk.0.ln1.weight", [1152], 0, f32_1152)])
            self.assertEqual(_run("gguf", str(p_ok)), 0)

            # Every single clip.vision.* key mismatch (plus INT32 wrong value) rejected with VIS_ERR_MISMATCH
            for bad_k, bad_vt, bad_v in (
                ("clip.vision.block_count", 4, 24),
                ("clip.vision.block_count", 5, -1),
                ("clip.vision.embedding_length", 4, 1024),
                ("clip.vision.feed_forward_length", 4, 4096),
                ("clip.vision.projection_dim", 4, 4096),
                ("clip.vision.attention.head_count", 4, 12),
                ("clip.vision.patch_size", 4, 14),
                ("clip.vision.spatial_merge_size", 4, 4),
                ("clip.vision.image_size", 4, 512),
            ):
                p = tdp / "bad_kv.gguf"
                _make_gguf(p, [(bad_k, bad_vt, bad_v)], [])
                self.assertEqual(_run("gguf", str(p)), VIS_ERR_MISMATCH, f"failed to reject {bad_k}={bad_v}")

            # Wrong GGUF tensor shapes (transposed 2D, wrong 1D, wrong patch, orphan patch.1)
            for label, tensors in (
                ("transposed_qkv", [("v.blk.0.attn_qkv.weight", [3456, 1152], 1, b"\0" * (3456 * 1152 * 2))]),
                ("wrong_1d", [("v.blk.0.ln1.weight", [1024], 0, b"\0" * (1024 * 4))]),
                ("wrong_patch", [("v.patch_embd.weight", [14, 14, 3, 1152], 1, b"\0" * (14 * 14 * 3 * 1152 * 2))]),
                ("orphan_patch1", [("v.patch_embd.weight.1", [16, 16, 3, 1152], 1, b"\0" * (16 * 16 * 3 * 1152 * 2))]),
                ("dup_blk_slot", [
                    ("v.blk.0.ln1.weight", [1152], 0, f32_1152),
                    ("v.blk.0.ln1.weight", [1152], 0, f32_1152),
                ]),
                ("dup_patch0", [
                    ("v.patch_embd.weight", [16, 16, 3, 1152], 1, b"\0" * (16 * 16 * 3 * 1152 * 2)),
                    ("v.patch_embd.weight", [16, 16, 3, 1152], 1, b"\0" * (16 * 16 * 3 * 1152 * 2)),
                ]),
            ):
                p = tdp / f"bad_{label}.gguf"
                _make_gguf(p, good_kvs, tensors)
                self.assertEqual(_run("gguf", str(p)), VIS_ERR_MISMATCH, f"failed to reject GGUF {label}")

            # Safetensors valid shard + cross-shard duplicate rejection
            st_ok = tdp / "ok.safetensors"
            _make_st(
                st_ok,
                json.dumps({
                    "model.visual.blocks.0.norm1.weight": {
                        "dtype": "F32", "shape": [1152], "data_offsets": [0, len(f32_1152)],
                    }
                }).encode(),
                f32_1152,
            )
            self.assertEqual(_run("st", str(st_ok)), 0)
            self.assertEqual(_run("st", str(st_ok), str(st_ok)), VIS_ERR_MISMATCH)

            # Safetensors missing/duplicate shape, wrong shapes, and oversized trailing byte_len
            for label, hdr_bytes, payload, exp_rc in (
                (
                    "missing_shape",
                    json.dumps({"model.visual.blocks.0.norm1.weight": {"dtype": "F32", "data_offsets": [0, 4608]}}).encode(),
                    f32_1152,
                    VIS_ERR_FORMAT,
                ),
                (
                    "dup_shape_key",
                    b'{"model.visual.blocks.0.norm1.weight":{"dtype":"F32","shape":[1152],"shape":[1152],"data_offsets":[0,4608]}}',
                    f32_1152,
                    VIS_ERR_FORMAT,
                ),
                (
                    "transposed_qkv",
                    json.dumps({"model.visual.blocks.0.attn.qkv.weight": {"dtype": "F16", "shape": [1152, 3456], "data_offsets": [0, 3456 * 1152 * 2]}}).encode(),
                    b"\0" * (3456 * 1152 * 2),
                    VIS_ERR_MISMATCH,
                ),
                (
                    "wrong_1d",
                    json.dumps({"model.visual.blocks.0.norm1.weight": {"dtype": "F32", "shape": [1024], "data_offsets": [0, 4096]}}).encode(),
                    b"\0" * 4096,
                    VIS_ERR_MISMATCH,
                ),
                (
                    "wrong_5d_patch",
                    json.dumps({"model.visual.patch_embed.proj.weight": {"dtype": "F16", "shape": [1152, 3, 1, 16, 16], "data_offsets": [0, 1152 * 768 * 2]}}).encode(),
                    b"\0" * (1152 * 768 * 2),
                    VIS_ERR_MISMATCH,
                ),
                (
                    "trailing_bytes",
                    json.dumps({"model.visual.blocks.0.norm1.weight": {"dtype": "F32", "shape": [1152], "data_offsets": [0, 4612]}}).encode(),
                    b"\0" * 4612,
                    VIS_ERR_BOUNDS,
                ),
            ):
                p = tdp / f"bad_{label}.safetensors"
                _make_st(p, hdr_bytes, payload)
                self.assertEqual(_run("st", str(p)), exp_rc, f"failed to reject safetensors {label}")

            # Per-slot completeness bitmask checks (spoofed total counts MUST fail!)
            self.assertEqual(_run("complete"), 0)

    @unittest.skipUnless(
        shutil.which("nasm")
        and shutil.which("ld")
        and (REPO_ROOT / "build/qwen38_engine.o").is_file(),
        "requires nasm, ld, and built engine objects",
    )
    def test_vision_dma_chunked_error_and_cache_no_poison(self):
        # 1. Static guard: every vis_gpu_dma_*_chunked and gpu_dma_copy call in vision_engine.inc
        #    must immediately check rax (test rax, rax + jnz/js).
        ve_lines = (REPO_ROOT / "engine/qwen38/vision_engine.inc").read_text(encoding="utf-8").splitlines()
        checked_calls = 0
        for idx, line in enumerate(ve_lines):
            stripped = line.split(";", 1)[0].strip()
            if stripped in (
                "call    vis_gpu_dma_h2d_chunked",
                "call    vis_gpu_dma_d2h_chunked",
                "call    gpu_dma_copy",
            ):
                nxt = [ve_lines[j].split(";", 1)[0].strip() for j in range(idx + 1, min(idx + 4, len(ve_lines)))]
                self.assertTrue(
                    len(nxt) >= 2 and nxt[0].startswith("test") and "rax, rax" in nxt[0]
                    and (nxt[1].startswith("jnz") or nxt[1].startswith("js")),
                    f"vision_engine.inc:{idx+1} unchecked DMA call: {stripped!r} -> {nxt}",
                )
                checked_calls += 1
        self.assertGreaterEqual(checked_calls, 14)

        # 2. Live execution linking real build/qwen38_engine.o against mock gpu_dma_copy:
        #    (a) 6 MiB H2D fails on chunk 2 -> returns -1 immediately.
        #    (b) 6 MiB D2H fails on chunk 2 -> returns -1 and leaves chunk 2 dst untouched.
        #    (c) q38_vision_encode_all fails on D2H readback (7th DMA call) -> returns -1
        #        AND does NOT insert into SHA-256 cache (vis_cache_get == 0).
        #    (d) Control: when 7th DMA call succeeds -> returns 0 AND vis_cache_get == 1.
        dma_asm = r"""
bits 64
default rel

global _start
global g_gpu, g_gpu1, g_peer_enabled, g_gpu_poisoned, g_gpu_wait_poll_fn, g_nvl_abort_ptrs
global gpu_init, gpu_init_peer, gpu_set_active, gpu_get_fb_size, gpu_alloc, gpu_free
global gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_fill_qmd_base, gpu_dma_copy
global sys_write_str, sys_print_u64, sys_print_hex64
global g_decode_raw, g_decode_compact

extern vis_gpu_dma_h2d_chunked, vis_gpu_dma_d2h_chunked, q38_vision_encode_all
extern vis_cache_init, vis_cache_get, vis_cache_destroy
extern g_vis_xfer_va, g_vis_cache, g_vis_imgs, g_vis_readback_buf, g_vis_weights
extern g_vis_n_images, g_dev, g_async_ce

%define SYS_mmap 9
%define SYS_exit_group 231

section .bss
alignb 64
g_gpu:              resb 256
g_gpu1:             resb 256
g_mmio_dummy:       resb 4096
g_peer_enabled:     resd 1
g_gpu_poisoned:     resd 1
g_decode_raw:       resd 1
g_decode_compact:   resd 1
alignb 8
g_gpu_wait_poll_fn: resq 1
g_nvl_abort_ptrs:   resq 2
g_dma_calls:        resd 1
g_dma_fail_on:      resd 1
g_out_ptr:          resq 1
g_rgb_dummy:        resb 4096

section .text
gpu_init:
gpu_init_peer:
gpu_set_active:
gpu_get_fb_size:
gpu_alloc:
gpu_free:
gpu_submit_compute:
gpu_submit_copy:
gpu_wait_u64:
gpu_fill_qmd_base:
sys_write_str:
sys_print_u64:
sys_print_hex64:
    xor     eax, eax
    ret

gpu_dma_copy:
    inc     dword [rel g_dma_calls]
    mov     eax, [rel g_dma_fail_on]
    test    eax, eax
    jz      .ok
    cmp     [rel g_dma_calls], eax
    jne     .ok
    mov     rax, -1
    ret
.ok:
    xor     eax, eax
    ret

alloc_anon:
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .oom
    ret
.oom:
    mov     edi, 88
    mov     eax, SYS_exit_group
    syscall

_start:
    ; Map staging (4 MiB) + 6 MiB src/dst + scratch GPU tables
    mov     rdi, (4 << 20)
    call    alloc_anon
    mov     [rel g_vis_xfer_va], rax
    mov     byte [rax], 0x5A                    ; distinct pattern in staging

    mov     rdi, (6 << 20)
    call    alloc_anon
    mov     r12, rax                            ; 6 MiB host buf

    ; (a) 6 MiB H2D: fail on chunk 2 -> returns -1 after exactly 2 calls
    mov     dword [rel g_dma_calls], 0
    mov     dword [rel g_dma_fail_on], 2
    xor     edi, edi
    mov     rsi, 0x10000000
    mov     rdx, r12
    mov     rcx, (6 << 20)
    call    vis_gpu_dma_h2d_chunked
    cmp     rax, -1
    jne     .f1
    cmp     dword [rel g_dma_calls], 2
    jne     .f2

    ; (b) 6 MiB D2H: chunk 2 sentinel 0xCC MUST NOT be overwritten when chunk 2 fails
    mov     byte [r12 + (4 << 20)], 0xCC
    mov     dword [rel g_dma_calls], 0
    mov     dword [rel g_dma_fail_on], 2
    xor     edi, edi
    mov     rsi, r12
    mov     rdx, 0x10000000
    mov     rcx, (6 << 20)
    call    vis_gpu_dma_d2h_chunked
    cmp     rax, -1
    jne     .f3
    cmp     byte [r12 + (4 << 20)], 0xCC
    jne     .f4

    ; Wire minimal scratch device structs for q38_vision_encode_all (1 image: 32x32, N_p=4, N_m=1)
    lea     rax, [rel g_mmio_dummy]
    mov     [rel g_gpu + 88], rax               ; GPU_MMIO_PTR
    mov     rdi, (8 << 20)
    call    alloc_anon
    mov     [rel g_dev + 8], rax                ; G_QMD_VA (covers slot 6016..6143)
    mov     rdi, 0x10000
    call    alloc_anon
    mov     [rel g_dev + 16], rax               ; G_CTRL_VA
    mov     qword [rel g_dev + 24], 0x10000000  ; G_WF16_VA (never deref'd by mock DMA)
    mov     qword [rel g_dev + 32], 0x20000000  ; G_ACT_VA
    mov     rdi, (2 << 20)
    call    alloc_anon
    mov     [rel g_async_ce + 48], rax          ; ACE_GPFIFO_VA
    mov     rdi, 0x10000
    call    alloc_anon
    mov     [rel g_async_ce + 56], rax          ; ACE_PB_VA
    lea     rax, [rel g_gpu]
    mov     [rel g_async_ce + 80], rax          ; ACE_GPU_CTX
    mov     qword [rel g_vis_weights + 0], 0x30000000
    mov     [rel g_vis_readback_buf], r12

    lea     rdi, [rel g_vis_cache]
    mov     rsi, (1 << 20)
    mov     edx, 16
    call    vis_cache_init
    test    eax, eax
    jnz     .f5

    ; Populate g_vis_imgs[0] (32x32 -> w_m=1, h_m=1, n_m=1, n_p=4)
    mov     dword [rel g_vis_n_images], 1
    lea     rbx, [rel g_vis_imgs]
    lea     rax, [rel g_rgb_dummy]
    mov     [rbx + 16], rax                     ; VI_RGB_PTR
    mov     qword [rbx + 24], 32 * 32 * 3       ; VI_RGB_LEN
    mov     dword [rbx + 32], 32                ; VI_W_IN
    mov     dword [rbx + 36], 32                ; VI_H_IN
    mov     dword [rbx + 40], 96                ; VI_STRIDE
    mov     dword [rbx + 44], 32                ; VI_W_OUT
    mov     dword [rbx + 48], 32                ; VI_H_OUT
    mov     dword [rbx + 52], 1                 ; VI_W_M
    mov     dword [rbx + 56], 1                 ; VI_H_M
    mov     dword [rbx + 60], 1                 ; VI_N_M
    mov     dword [rbx + 64], 4                 ; VI_N_P
    mov     rax, 0x1122334455667788
    mov     [rbx + 80], rax                     ; VI_SHA256

    ; (c) Fail on 7th gpu_dma_copy (D2H readback after 6 H2D uploads in vis_run_single_image_gpu0!)
    mov     dword [rel g_dma_calls], 0
    mov     dword [rel g_dma_fail_on], 7
    call    q38_vision_encode_all
    test    rax, rax
    jns     .f6
    cmp     dword [rel g_dma_calls], 7
    jne     .f7

    ; SHA-256 cache MUST STILL BE A MISS (0) — failed readback must NEVER call vis_cache_put!
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + 80]
    mov     edx, 32
    mov     ecx, 32
    lea     r8,  [rel g_out_ptr]
    xor     r9d, r9d
    push    qword 0
    call    vis_cache_get
    add     rsp, 8
    test    eax, eax
    jnz     .f8

    ; (d) Control: allow all DMAs to succeed -> encode returns 0 AND cache is now a HIT (1)!
    mov     dword [rel g_dma_calls], 0
    mov     dword [rel g_dma_fail_on], 0
    call    q38_vision_encode_all
    test    rax, rax
    jnz     .f9
    lea     rdi, [rel g_vis_cache]
    lea     rsi, [rbx + 80]
    mov     edx, 32
    mov     ecx, 32
    lea     r8,  [rel g_out_ptr]
    xor     r9d, r9d
    push    qword 0
    call    vis_cache_get
    add     rsp, 8
    cmp     eax, 1
    jne     .f10

    lea     rdi, [rel g_vis_cache]
    call    vis_cache_destroy
    xor     edi, edi
    mov     eax, SYS_exit_group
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
.ex:
      mov eax, SYS_exit_group
      syscall
"""
        engine_objs = tuple(
            REPO_ROOT / "build" / obj
            for obj in (
                "qwen38_engine.o",
                "kernels_all_q38.o",
                "gguf_qwen38.o",
                "gguf_dflash2.o",
                "safetensors_vfp6.o",
                "tokenizer_gguf.o",
                "syscalls.o",
                "tokenizer.o",
                "pretok.o",
                "math.o",
            )
        )
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_vis_dma", dma_asm, extra_objs=engine_objs)
            res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
            self.assertEqual(res.returncode, 0, f"vision DMA/cache test failed rc={res.returncode}: {res.stderr}")

    @unittest.skipUnless(shutil.which("nasm") and shutil.which("ld"), "requires nasm and ld")
    def test_urc_kv_mode3_blk_size_and_namespace_salt_separation(self):
        """Native x86-64 verification of URC kv_mode=3 (K8V4) 53,248 B/blk/layer
        (851,968 B/blk/rank) and namespace salt separation vs Q8, FP4-NoPE, and
        uncentered vs centered K8V4."""
        asm_src = r"""
bits 64
default rel
%include "prefix_cache_x86.inc"

global _start

section .bss
alignb 64
g_cfg:      resb PFX_CFG_SIZE
g_ctx:      resb 512
g_toks:     resd 128
g_matched:  resd 1
alignb 8
out_u64:    resq 20

section .text
_start:
    lea     r12, [rel out_u64]

    ; 1. Per-layer 64-token KV block byte counts for kv_mode 0..4
    xor     ebx, ebx
.blp:
    mov     edi, ebx
    call    pfx_kv_blk_bytes_per_layer
    mov     [r12 + rbx*8], rax
    inc     ebx
    cmp     ebx, 5
    jb      .blp

    ; 2. Namespace salts across Q8, uncentered K8V4, centered K8V4 (H1/H2), FP4-NoPE (H1), vision+K8V4
    xor     edi, edi
    mov     esi, PFX_KV_MODE_Q8
    xor     edx, edx
    call    pfx_mix_kv_salt
    mov     [r12 + 5*8], rax                ; s_q8

    xor     edi, edi
    mov     esi, PFX_KV_MODE_K8V4
    xor     edx, edx
    call    pfx_mix_kv_salt
    mov     [r12 + 6*8], rax                ; s_k8_unc

    xor     edi, edi
    mov     esi, PFX_KV_MODE_K8V4
    mov     rdx, 0x1122334455667788
    call    pfx_mix_kv_salt
    mov     [r12 + 7*8], rax                ; s_k8_c1

    xor     edi, edi
    mov     esi, PFX_KV_MODE_K8V4
    mov     rdx, 0x8877665544332211
    call    pfx_mix_kv_salt
    mov     [r12 + 8*8], rax                ; s_k8_c2

    xor     edi, edi
    mov     esi, PFX_KV_MODE_FP4_NOPE
    mov     rdx, 0x1122334455667788
    call    pfx_mix_kv_salt
    mov     [r12 + 9*8], rax                ; s_fp4_c1

    mov     rdi, 0xAABBCCDDEEFF0011
    mov     esi, PFX_KV_MODE_K8V4
    mov     rdx, 0x1122334455667788
    call    pfx_mix_kv_salt
    mov     [r12 + 10*8], rax               ; s_k8_vis

    ; Deterministic repeat check for s_k8_c1
    xor     edi, edi
    mov     esi, PFX_KV_MODE_K8V4
    mov     rdx, 0x1122334455667788
    call    pfx_mix_kv_salt
    mov     [r12 + 11*8], rax               ; s_k8_c1_rep

    ; 3. Full URC context with kv_mode=3 exact block size = 16 * 53,248 = 851,968 B/rank
    lea     rbx, [rel g_cfg]
    mov     qword [rbx + PFX_CFG_RAM_BUDGET], 0
    mov     qword [rbx + PFX_CFG_ARENA_PTR], 0
    mov     qword [rbx + PFX_CFG_GDN_BYTES], 64
    mov     edi, PFX_KV_MODE_K8V4
    call    pfx_kv_blk_bytes_per_layer
    shl     eax, 4                          ; 16 * 53,248 = 851,968 B
    mov     [rbx + PFX_CFG_KV_BLK_BYTES], eax
    mov     dword [rbx + PFX_CFG_BLK_TOKS], 64
    mov     dword [rbx + PFX_CFG_MAX_SLOTS], 4
    mov     dword [rbx + PFX_CFG_MAX_KV_BLKS], 4
    mov     dword [rbx + PFX_CFG_MAX_BLKS_SLOT], 16
    mov     dword [rbx + PFX_CFG_MAX_TOKS_SLOT], 512
    mov     dword [rbx + PFX_CFG_N_RANKS], 2
    mov     dword [rbx + PFX_CFG_FLAGS], PFX_CFGF_NO_HUGETLB
    mov     dword [rbx + PFX_CFG_STRIDE], 2048
    mov     dword [rbx + PFX_CFG_SEM_TOK], 248046

    lea     rdi, [rel g_ctx]
    mov     rsi, rbx
    xor     edx, edx
    call    pfx_init
    test    rax, rax
    js      .die
    mov     rax, [rel g_ctx + PFX_CTX_KV_RAW_BYTES]
    mov     [r12 + 12*8], rax               ; expect 851968

    xor     ecx, ecx
    lea     rdi, [rel g_toks]
.ft:
    lea     eax, [ecx + 2000]
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, 128
    jb      .ft

    ; Insert 128-tok checkpoint under centered K8V4 salt (s_k8_c1)
    lea     rdi, [rel g_ctx]
    mov     rsi, [r12 + 7*8]
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    mov     ecx, 2
    xor     r8d, r8d
    mov     r9d, PFX_INVALID_ID
    push    qword PFX_SLF_PROMPT_END
    call    pfx_insert_checkpoint_cow
    add     rsp, 8
    movsxd  rax, eax
    mov     [r12 + 13*8], rax               ; inserted slot_id (>= 0)

    ; Lookup under matching s_k8_c1 -> HIT (slot_id, matched=128)
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    movsxd  rax, eax
    mov     [r12 + 14*8], rax
    mov     eax, [rel g_matched]
    mov     [r12 + 15*8], rax

    ; Lookup under Q8 salt -> MUST MISS (-4)
    lea     rdi, [rel g_ctx]
    mov     rsi, [r12 + 5*8]
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    movsxd  rax, eax
    mov     [r12 + 16*8], rax

    ; Lookup under uncentered K8V4 salt -> MUST MISS (-4)
    lea     rdi, [rel g_ctx]
    mov     rsi, [r12 + 6*8]
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    movsxd  rax, eax
    mov     [r12 + 17*8], rax

    ; Lookup under alt-centered K8V4 salt (s_k8_c2) -> MUST MISS (-4)
    lea     rdi, [rel g_ctx]
    mov     rsi, [r12 + 8*8]
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    movsxd  rax, eax
    mov     [r12 + 18*8], rax

    ; Lookup under centered FP4-NoPE salt (s_fp4_c1) -> MUST MISS (-4)
    lea     rdi, [rel g_ctx]
    mov     rsi, [r12 + 9*8]
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    lea     rcx, [rel g_matched]
    call    pfx_lookup_longest
    movsxd  rax, eax
    mov     [r12 + 19*8], rax

    lea     rdi, [rel g_ctx]
    call    pfx_destroy

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, 20*8
    syscall
    xor     edi, edi
    mov     eax, 231
    syscall
.die:
    mov     edi, 1
    mov     eax, 231
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_urc_k8v4", asm_src)
            res = subprocess.run([str(exe)], capture_output=True, timeout=15)
            self.assertEqual(res.returncode, 0, f"URC kv_mode=3 test failed rc={res.returncode}")
            vals = struct.unpack("<13Q7q", res.stdout)
            # Per-layer 64-tok block bytes: FP16, Q8, FP4-NoPE, K8V4, invalid
            self.assertEqual(vals[0:5], (131072, 69632, 40960, 53248, 0))
            # Salt separation
            s_q8, s_k8_unc, s_k8_c1, s_k8_c2, s_fp4_c1, s_k8_vis, s_k8_c1_rep = vals[5:12]
            self.assertEqual(s_q8, 0)
            self.assertEqual(s_fp4_c1, 0x1122334455667788)
            self.assertEqual(s_k8_c1, s_k8_c1_rep)
            distinct_salts = {s_q8, s_k8_unc, s_k8_c1, s_k8_c2, s_fp4_c1, s_k8_vis}
            self.assertEqual(len(distinct_salts), 6, f"salt collision detected: {vals[5:11]}")
            # URC raw block bytes & lookup isolation
            self.assertEqual(vals[12], 16 * 53248)
            slot_id = vals[13]
            self.assertGreaterEqual(slot_id, 0)
            self.assertEqual(vals[14], slot_id)
            self.assertEqual(vals[15], 128)
            # All 4 cross-mode / cross-centering lookups must return PFX_ERR_NOTFOUND (-4)
            self.assertEqual(vals[16:20], (-4, -4, -4, -4))

    @unittest.skipUnless(
        shutil.which("nasm")
        and shutil.which("ld")
        and (REPO_ROOT / "build/qwen38_engine.o").is_file(),
        "requires nasm, ld, and built engine objects",
    )
    def test_k8v4_multislot_kv_ptrs_urc_dma_and_pbt_graph_native(self):
        """Native x86-64 test linking real build/qwen38_engine.o to verify:
        1. pbt_fill_slot_kv_q8 exact Q8 vs K8V4 4-plane pointer layout across slots 0..3 & ranks 0..1.
        2. q38_pfx_effective_ns_salt separation across Q8, uncentered K8V4, centered K8V4, FP4-NoPE.
        3. pr4_pfx_ce_submit_kv_blk exact 64-DMA NVC3B5 pushbuffer (2,336 B <= 12 KiB, 53,248 B/L)
           for both D2H and H2D at blk_idx=0 and blk_idx=5.
        4. pbt_build_graph batched multi-slot K8V4 U=4 R=4 B_tot=16 QMD emission (48 batched QMDs/GPU,
           AttnSlotDesc 4-plane K8V4 pointers, v_center_va at 0x1b0 & 0x190, g_pbt_fa_qmd_cnt == 16)
           and B=1 single-slot fast path (.pbg_fa_emit_1_k8v4: 48 QMDs/GPU + active_sk trim cnt == 16)."""
        harness_asm = r"""
bits 64
default rel

global _start
global g_gpu, g_gpu1, g_peer_enabled, g_gpu_poisoned, g_gpu_wait_poll_fn, g_nvl_abort_ptrs
global gpu_init, gpu_init_peer, gpu_set_active, gpu_get_fb_size, gpu_alloc, gpu_free
global gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_fill_qmd_base, gpu_dma_copy
global sys_write_str, sys_print_u64, sys_print_hex64
global g_decode_raw, g_decode_compact

extern pbt_fill_slot_kv_q8, pbt_build_graph
extern pr4_pfx_ce_submit_kv_blk, q38_pfx_effective_ns_salt
extern g_dev, g_async_ce, g_max_seq, g_kv_q8, g_kv_k8v4, g_kv_fp4_nope
extern g_kv_q8_layer_bytes, g_rope_sin_off, g_kv_v_center_va, g_kv_v_center_hash
extern g_pbt_kv_va, g_pbt_kv_slot_bytes, g_pbt_qmd_va, g_pbt_st_va, g_pbt_nqmd, g_pbt_fa_qmd_cnt
extern sass_kernels_start
extern k_qk_norm_rope_kv_256_batch_q38, k_kv_write_k8v4_sm70
extern k_fa_verify_hmma_k8v4_sm70, k_flash_decode_q8_0_64_red_sm70
extern k_kv_write_q8_0_64_sm70, k_fa_verify_hmma_q8_0_64_sm70
extern k_qk_norm_rope_kv_write_q8_0_64_ms_sm70, k_fa_verify_hmma_q8_0_64_ms_sm70
extern k_flash_decode_q8_0_64_red_ms_sm70
extern k_qk_norm_rope_kv_write_k8v4_ms_sm70, k_fa_verify_hmma_k8v4_ms_sm70

%define G_PROG_VA           0
%define G_CTRL_VA           16
%define G_WF16_VA           24
%define G_ACT_VA            32
%define G_ST_VA             40
%define G_PEER_VA           56
%define G_ROPE_VA           64
%define G_KV_Q8_VA          216
%define G_STRIDE            256
%define QSLOT_STRIDE        0x400
%define QSLOT_CBUF_OFF      0x100
%define PBT_ATTN_DESC_OFF   0x3A0000
%define ACE_GPFIFO_VA       48
%define ACE_PB_VA           56
%define ACE_PUT             64
%define ACE_GPU_CTX         80
%define PFX_ACE_PB_OFF      0x5000

section .rodata
align 4
pbt_slots:  dd 0, 1, 2, 3
pbt_ks:     dd 4, 4, 4, 4
pbt_b1_sl:  dd 0
pbt_b1_ks:  dd 1

section .bss
alignb 64
g_gpu:              resb 256
g_gpu1:             resb 256
g_mmio_dummy:       resb 4096
g_peer_enabled:     resd 1
g_gpu_poisoned:     resd 1
g_decode_raw:       resd 1
g_decode_compact:   resd 1
alignb 8
g_gpu_wait_poll_fn: resq 1
g_nvl_abort_ptrs:   resq 2

alignb 4096
g_ace_pb_buf:       resb 65536
g_ace_gpfifo_buf:   resb 0x100000
g_ctrl_buf0:        resb 65536
g_ctrl_buf1:        resb 65536
g_qmd_buf0:         resb 0x400000
g_qmd_buf1:         resb 0x400000

alignb 64
; Output packet written to stdout:
;   0..23   u64[24] = 6 calls x 4 ptrs from pbt_fill_slot_kv_q8 (192 B)
;   24..28  u64[5]  = 5 effective ns salts (40 B)
;   29..32  u64[4]  = GPFIFO entries for D2H blk0, H2D blk0, D2H blk5, H2D blk5 (32 B)
;   33..43  u64[11] = expected kernel offsets (11 kernels relative to sass_kernels_start) (88 B)
;   44..45  u64[2]  = U=4 nqmd[0], nqmd[1] (16 B)
;   46..47  u64[2]  = U=4 fa_qmd_cnt[0][0], fa_qmd_cnt[1][0] (16 B)
;   48..49  u64[2]  = B=1 nqmd[0], nqmd[1] (16 B)
;   50..51  u64[2]  = B=1 fa_qmd_cnt[0][0], fa_qmd_cnt[1][0] (16 B)
;   52..53  u64[2]  = g_qmd_buf0 VA, g_qmd_buf1 VA (16 B)
; Total header = 54 * 8 = 432 B
; Followed by:
;   pb_d2h_b0  (2336 B)
;   pb_h2d_b0  (2336 B)
;   pb_d2h_b5  (2336 B)
;   pb_h2d_b5  (2336 B)
;   U=4 AttnSlotDesc dump: 2 ranks x 16 layers x 4 slots x 64 B = 8192 B
;   compact QMD records for U=4 (rank 0 + rank 1) then B=1 (rank 0 + rank 1):
;     Each QMD record = 16 u64s (128 B):
;       [0]=prog_off, [1]=(gx | gy<<32), [2]=(gz | bx<<32),
;       [3..15]=c0[0x160..0x1c0] (13 u64s)
out_hdr:            resq 54
out_pb_d2h0:        resb 2336
out_pb_h2d0:        resb 2336
out_pb_d2h5:        resb 2336
out_pb_h2d5:        resb 2336
out_descs:          resb (2 * 16 * 4 * 64)
out_qmds:           resb (4 * 1024 * 128)
cbuf_tmp:           resb 64

section .text
gpu_init:
gpu_init_peer:
gpu_set_active:
gpu_get_fb_size:
gpu_alloc:
gpu_free:
gpu_submit_compute:
gpu_submit_copy:
gpu_wait_u64:
gpu_dma_copy:
sys_write_str:
sys_print_u64:
sys_print_hex64:
    xor     eax, eax
    ret

; Mock gpu_fill_qmd_base(rdi=qmd, rsi=prog_va, rdx=cbuf_sz, rcx=cbuf_va, r8d=regs, r9d=smem)
gpu_fill_qmd_base:
    push    rdi
    cld
    xor     eax, eax
    mov     ecx, 64                         ; zero 256 B QMD header
    rep     stosd
    pop     rdi
    mov     [rdi + 48*4], esi               ; PROGRAM_ADDRESS_LOWER
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rdi + 49*4], eax               ; PROGRAM_ADDRESS_UPPER
    ret

write_exact:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.wlp:
    test    r12, r12
    jz      .wdn
    mov     eax, 1
    mov     edi, 1
    mov     rsi, rbx
    mov     rdx, r12
    syscall
    test    rax, rax
    jle     .werr
    add     rbx, rax
    sub     r12, rax
    jmp     .wlp
.wdn:
    pop     r12
    pop     rbx
    ret
.werr:
    mov     edi, 97
    mov     eax, 231
    syscall

; copy_2336(rdi=dst, rsi=src)
copy_2336:
    cld
    mov     ecx, 2336 / 8
    rep     movsq
    ret

; copy_u4_descs(rdi=dst, rsi=qmd_base) -> copies 16 FA layers x wave 0 x 4 slots x 64 B = 4096 B
copy_u4_descs:
    xor     r8d, r8d
.cdl:
    cmp     r8d, 16
    jae     .cdd
    mov     rax, r8
    shl     rax, 12                         ; (fa * 4 + 0) << 10
    add     rax, PBT_ATTN_DESC_OFF
    add     rax, rsi
    cld
    push    rsi
    mov     rsi, rax
    mov     ecx, (4 * 64) / 8
    rep     movsq
    pop     rsi
    inc     r8d
    jmp     .cdl
.cdd:
    ret

; pack_qmds(rdi=dst, rsi=qmd_base, edx=nqmd, rcx=prog_base) -> rax = bytes written
pack_qmds:
    xor     r8d, r8d
.pql:
    cmp     r8d, edx
    jae     .pqd
    mov     r9, r8
    shl     r9, 10
    add     r9, rsi                         ; qmd_ptr
    mov     eax, [r9 + 48*4]
    mov     r10d, [r9 + 49*4]
    shl     r10, 32
    or      rax, r10
    sub     rax, rcx                        ; prog_off
    mov     [rdi + 0], rax
    mov     eax, [r9 + 12*4]                ; gx
    mov     r10d, [r9 + 13*4]               ; gy
    shl     r10, 32
    or      rax, r10
    mov     [rdi + 8], rax
    mov     eax, [r9 + 14*4]                ; gz
    mov     r10d, [r9 + 18*4]               ; (bx << 16) | ver
    shr     r10d, 16
    shl     r10, 32
    or      rax, r10
    mov     [rdi + 16], rax
    ; Copy 13 u64s from cbuf0 + 0x160..0x1c0
    lea     r10, [r9 + QSLOT_CBUF_OFF + 0x160]
    xor     r11d, r11d
.c0l:
    mov     rax, [r10 + r11*8]
    mov     [rdi + 24 + r11*8], rax
    inc     r11d
    cmp     r11d, 13
    jb      .c0l
    add     rdi, 128
    inc     r8d
    jmp     .pql
.pqd:
    mov     eax, edx
    shl     rax, 7
    ret

_start:
    ; --- Setup mock device bases ---
    mov     qword [rel g_dev + G_KV_Q8_VA],            0x10000000
    mov     qword [rel g_dev + G_STRIDE + G_KV_Q8_VA], 0x20000000
    mov     qword [rel g_pbt_kv_va],                   0x30000000
    mov     qword [rel g_pbt_kv_va + 8],               0x40000000
    mov     dword [rel g_kv_q8], 1
    mov     dword [rel g_kv_fp4_nope], 0

    ; --- 1. pbt_fill_slot_kv_q8: 3 Q8 cases (M=4096) + 3 K8V4 cases (M=16384) ---
    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_max_seq], 4096
    mov     rax, 4096 * 1088
    mov     [rel g_kv_q8_layer_bytes], rax
    shl     rax, 4
    mov     [rel g_pbt_kv_slot_bytes], rax

    ; Case 0: Q8 rank=0 slot=0 fa=0
    xor     r13d, r13d
    xor     edi, edi
    xor     ebp, ebp
    lea     rdx, [rel out_hdr + 0*8]
    xor     esi, esi
    call    pbt_fill_slot_kv_q8
    ; Case 1: Q8 rank=0 slot=3 fa=15
    xor     r13d, r13d
    mov     edi, 3
    mov     ebp, 15
    lea     rdx, [rel out_hdr + 4*8]
    xor     esi, esi
    call    pbt_fill_slot_kv_q8
    ; Case 2: Q8 rank=1 slot=2 fa=7
    mov     r13d, 1
    mov     edi, 2
    mov     ebp, 7
    lea     rdx, [rel out_hdr + 8*8]
    xor     esi, esi
    call    pbt_fill_slot_kv_q8

    ; Switch to K8V4, M=16384
    mov     dword [rel g_kv_k8v4], 1
    mov     dword [rel g_max_seq], 16384
    mov     rax, 16384 * 832
    mov     [rel g_kv_q8_layer_bytes], rax
    shl     rax, 4
    mov     [rel g_pbt_kv_slot_bytes], rax

    ; Case 3: K8V4 rank=0 slot=0 fa=0
    xor     r13d, r13d
    xor     edi, edi
    xor     ebp, ebp
    lea     rdx, [rel out_hdr + 12*8]
    xor     esi, esi
    call    pbt_fill_slot_kv_q8
    ; Case 4: K8V4 rank=0 slot=3 fa=15
    xor     r13d, r13d
    mov     edi, 3
    mov     ebp, 15
    lea     rdx, [rel out_hdr + 16*8]
    xor     esi, esi
    call    pbt_fill_slot_kv_q8
    ; Case 5: K8V4 rank=1 slot=2 fa=7
    mov     r13d, 1
    mov     edi, 2
    mov     ebp, 7
    lea     rdx, [rel out_hdr + 20*8]
    xor     esi, esi
    call    pbt_fill_slot_kv_q8

    ; --- 2. q38_pfx_effective_ns_salt across Q8 / K8V4 unc / K8V4 c1 / K8V4 c2 / FP4 c1 ---
    mov     dword [rel g_kv_fp4_nope], 0
    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_kv_q8], 1
    mov     qword [rel g_kv_v_center_hash], 0
    xor     edi, edi
    call    q38_pfx_effective_ns_salt
    mov     [rel out_hdr + 24*8], rax

    mov     dword [rel g_kv_k8v4], 1
    mov     qword [rel g_kv_v_center_hash], 0
    xor     edi, edi
    call    q38_pfx_effective_ns_salt
    mov     [rel out_hdr + 25*8], rax

    mov     rax, 0x1122334455667788
    mov     [rel g_kv_v_center_hash], rax
    xor     edi, edi
    call    q38_pfx_effective_ns_salt
    mov     [rel out_hdr + 26*8], rax

    mov     rax, 0x8877665544332211
    mov     [rel g_kv_v_center_hash], rax
    xor     edi, edi
    call    q38_pfx_effective_ns_salt
    mov     [rel out_hdr + 27*8], rax

    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_kv_q8], 0
    mov     dword [rel g_kv_fp4_nope], 1
    mov     rax, 0x1122334455667788
    mov     [rel g_kv_v_center_hash], rax
    xor     edi, edi
    call    q38_pfx_effective_ns_salt
    mov     [rel out_hdr + 28*8], rax

    ; --- 3. pr4_pfx_ce_submit_kv_blk under K8V4 (M=4096, layer_bytes=4096*832) ---
    mov     dword [rel g_kv_fp4_nope], 0
    mov     dword [rel g_kv_q8], 1
    mov     dword [rel g_kv_k8v4], 1
    mov     dword [rel g_max_seq], 4096
    mov     rax, 4096 * 832
    mov     [rel g_kv_q8_layer_bytes], rax
    shl     rax, 4
    mov     [rel g_pbt_kv_slot_bytes], rax
    mov     qword [rel g_rope_sin_off], 4096 * 128

    lea     rax, [rel g_mmio_dummy]
    mov     [rel g_gpu + 88], rax
    lea     rax, [rel g_ace_gpfifo_buf]
    mov     [rel g_async_ce + ACE_GPFIFO_VA], rax
    lea     rax, [rel g_ace_pb_buf]
    mov     [rel g_async_ce + ACE_PB_VA], rax
    lea     rax, [rel g_gpu]
    mov     [rel g_async_ce + ACE_GPU_CTX], rax
    mov     qword [rel g_async_ce + ACE_PUT], 0

    ; D2H blk_idx=0
    xor     edi, edi
    mov     rsi, 0x50000000
    xor     edx, edx
    xor     ecx, ecx
    call    pr4_pfx_ce_submit_kv_blk
    mov     rax, [rel g_ace_gpfifo_buf + 0*8]
    mov     [rel out_hdr + 29*8], rax
    lea     rdi, [rel out_pb_d2h0]
    lea     rsi, [rel g_ace_pb_buf + PFX_ACE_PB_OFF]
    call    copy_2336

    ; H2D blk_idx=0
    xor     edi, edi
    mov     rsi, 0x50000000
    xor     edx, edx
    mov     ecx, 1
    call    pr4_pfx_ce_submit_kv_blk
    mov     rax, [rel g_ace_gpfifo_buf + 1*8]
    mov     [rel out_hdr + 30*8], rax
    lea     rdi, [rel out_pb_h2d0]
    lea     rsi, [rel g_ace_pb_buf + PFX_ACE_PB_OFF]
    call    copy_2336

    ; D2H blk_idx=5
    xor     edi, edi
    mov     rsi, 0x50000000
    mov     edx, 5
    xor     ecx, ecx
    call    pr4_pfx_ce_submit_kv_blk
    mov     rax, [rel g_ace_gpfifo_buf + 2*8]
    mov     [rel out_hdr + 31*8], rax
    lea     rdi, [rel out_pb_d2h5]
    lea     rsi, [rel g_ace_pb_buf + PFX_ACE_PB_OFF]
    call    copy_2336

    ; H2D blk_idx=5
    xor     edi, edi
    mov     rsi, 0x50000000
    mov     edx, 5
    mov     ecx, 1
    call    pr4_pfx_ce_submit_kv_blk
    mov     rax, [rel g_ace_gpfifo_buf + 3*8]
    mov     [rel out_hdr + 32*8], rax
    lea     rdi, [rel out_pb_h2d5]
    lea     rsi, [rel g_ace_pb_buf + PFX_ACE_PB_OFF]
    call    copy_2336

    ; --- 4a. pbt_build_graph under K8V4 (U=4, ks=[4,4,4,4], B_tot=16) ---
    mov     qword [rel g_dev + G_PROG_VA],            0x01000000
    mov     qword [rel g_dev + G_STRIDE + G_PROG_VA], 0x02000000
    lea     rax, [rel g_ctrl_buf0]
    mov     [rel g_dev + G_CTRL_VA], rax
    lea     rax, [rel g_ctrl_buf1]
    mov     [rel g_dev + G_STRIDE + G_CTRL_VA], rax
    mov     qword [rel g_dev + G_WF16_VA],            0x03000000
    mov     qword [rel g_dev + G_STRIDE + G_WF16_VA], 0x04000000
    mov     qword [rel g_dev + G_ACT_VA],             0x05000000
    mov     qword [rel g_dev + G_STRIDE + G_ACT_VA],  0x06000000
    mov     qword [rel g_dev + G_ST_VA],              0x07000000
    mov     qword [rel g_dev + G_STRIDE + G_ST_VA],   0x08000000
    mov     qword [rel g_dev + G_PEER_VA],            0x09000000
    mov     qword [rel g_dev + G_STRIDE + G_PEER_VA], 0x0A000000
    mov     qword [rel g_dev + G_ROPE_VA],            0x0B000000
    mov     qword [rel g_dev + G_STRIDE + G_ROPE_VA], 0x0C000000
    lea     rax, [rel g_qmd_buf0]
    mov     [rel g_pbt_qmd_va], rax
    mov     [rel out_hdr + 52*8], rax
    lea     rax, [rel g_qmd_buf1]
    mov     [rel g_pbt_qmd_va + 8], rax
    mov     [rel out_hdr + 53*8], rax
    mov     qword [rel g_pbt_st_va],                  0x50000000
    mov     qword [rel g_pbt_st_va + 8],              0x60000000
    mov     rax, 0x0000000290000000
    mov     [rel g_kv_v_center_va], rax
    mov     rax, 0x0000000291000000
    mov     [rel g_kv_v_center_va + 8], rax

    lea     rdi, [rel pbt_slots]
    lea     rsi, [rel pbt_ks]
    mov     edx, 4
    mov     ecx, 16
    call    pbt_build_graph

    ; Record expected kernel offsets relative to sass_kernels_start
    lea     rcx, [rel sass_kernels_start]
    lea     rax, [rel k_qk_norm_rope_kv_256_batch_q38]
    sub     rax, rcx
    mov     [rel out_hdr + 33*8], rax
    lea     rax, [rel k_kv_write_k8v4_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 34*8], rax
    lea     rax, [rel k_fa_verify_hmma_k8v4_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 35*8], rax
    lea     rax, [rel k_flash_decode_q8_0_64_red_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 36*8], rax
    lea     rax, [rel k_kv_write_q8_0_64_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 37*8], rax
    lea     rax, [rel k_fa_verify_hmma_q8_0_64_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 38*8], rax
    lea     rax, [rel k_qk_norm_rope_kv_write_q8_0_64_ms_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 39*8], rax
    lea     rax, [rel k_fa_verify_hmma_q8_0_64_ms_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 40*8], rax
    lea     rax, [rel k_flash_decode_q8_0_64_red_ms_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 41*8], rax
    lea     rax, [rel k_qk_norm_rope_kv_write_k8v4_ms_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 42*8], rax
    lea     rax, [rel k_fa_verify_hmma_k8v4_ms_sm70]
    sub     rax, rcx
    mov     [rel out_hdr + 43*8], rax

    mov     eax, [rel g_pbt_nqmd]
    mov     [rel out_hdr + 44*8], rax
    mov     eax, [rel g_pbt_nqmd + 4]
    mov     [rel out_hdr + 45*8], rax
    mov     eax, [rel g_pbt_fa_qmd_cnt + 0*4]
    mov     [rel out_hdr + 46*8], rax
    mov     eax, [rel g_pbt_fa_qmd_cnt + 4*4]
    mov     [rel out_hdr + 47*8], rax

    ; Dump U=4 AttnSlotDesc tables for rank 0 and rank 1
    lea     rdi, [rel out_descs]
    lea     rsi, [rel g_qmd_buf0]
    call    copy_u4_descs
    lea     rdi, [rel out_descs + 4096]
    lea     rsi, [rel g_qmd_buf1]
    call    copy_u4_descs

    ; Pack compact QMD summaries for U=4 rank 0 and rank 1
    lea     rdi, [rel out_qmds]
    lea     rsi, [rel g_qmd_buf0]
    mov     edx, [rel g_pbt_nqmd]
    mov     rcx, 0x01000000
    call    pack_qmds
    mov     r14, rax

    lea     rdi, [rel out_qmds]
    add     rdi, r14
    lea     rsi, [rel g_qmd_buf1]
    mov     edx, [rel g_pbt_nqmd + 4]
    mov     rcx, 0x02000000
    call    pack_qmds
    add     r14, rax

    ; --- 4b. pbt_build_graph under K8V4 single-slot fast path (B=1, slots=[0], ks=[1]) ---
    lea     rdi, [rel pbt_b1_sl]
    lea     rsi, [rel pbt_b1_ks]
    mov     edx, 1
    mov     ecx, 1
    call    pbt_build_graph

    mov     eax, [rel g_pbt_nqmd]
    mov     [rel out_hdr + 48*8], rax
    mov     eax, [rel g_pbt_nqmd + 4]
    mov     [rel out_hdr + 49*8], rax
    mov     eax, [rel g_pbt_fa_qmd_cnt + 0*4]
    mov     [rel out_hdr + 50*8], rax
    mov     eax, [rel g_pbt_fa_qmd_cnt + 4*4]
    mov     [rel out_hdr + 51*8], rax

    lea     rdi, [rel out_qmds]
    add     rdi, r14
    lea     rsi, [rel g_qmd_buf0]
    mov     edx, [rel g_pbt_nqmd]
    mov     rcx, 0x01000000
    call    pack_qmds
    add     r14, rax

    lea     rdi, [rel out_qmds]
    add     rdi, r14
    lea     rsi, [rel g_qmd_buf1]
    mov     edx, [rel g_pbt_nqmd + 4]
    mov     rcx, 0x02000000
    call    pack_qmds
    add     r14, rax

    ; Write header + 4 PBs + U=4 descs + packed QMDs
    lea     rdi, [rel out_hdr]
    mov     rsi, (54 * 8 + 4 * 2336 + 2 * 16 * 4 * 64)
    call    write_exact
    lea     rdi, [rel out_qmds]
    mov     rsi, r14
    call    write_exact

    xor     edi, edi
    mov     eax, 231
    syscall
"""
        engine_objs = tuple(
            REPO_ROOT / "build" / obj
            for obj in (
                "qwen38_engine.o",
                "kernels_all_q38.o",
                "gguf_qwen38.o",
                "gguf_dflash2.o",
                "safetensors_vfp6.o",
                "tokenizer_gguf.o",
                "syscalls.o",
                "tokenizer.o",
                "pretok.o",
                "math.o",
            )
        )
        with tempfile.TemporaryDirectory() as td:
            _, exe = _build_nasm_exe(Path(td), "test_k8v4_multislot_urc", harness_asm, extra_objs=engine_objs)
            res = subprocess.run([str(exe)], capture_output=True, timeout=15)
            self.assertEqual(res.returncode, 0, f"K8V4 engine test failed rc={res.returncode}: {res.stderr}")
            data = res.stdout
            hdr = struct.unpack_from("<54Q", data, 0)

            # 1. Verify pbt_fill_slot_kv_q8 Q8 vs K8V4 exact 4-plane pointers
            def exp_kv_ptrs(rank: int, slot: int, fa: int, max_seq: int, k8v4: bool):
                bpt = 832 if k8v4 else 1088
                lb = max_seq * bpt
                sb = 16 * lb
                slot_base = (0x10000000 if rank == 0 else 0x20000000) if slot == 0 else (
                    (0x30000000 if rank == 0 else 0x40000000) + (slot - 1) * sb
                )
                base = slot_base + fa * lb
                k_q8 = base
                k_sc = k_q8 + max_seq * 512
                v_q = k_sc + max_seq * 32
                v_sc = v_q + max_seq * (256 if k8v4 else 512)
                return (k_q8, k_sc, v_q, v_sc)

            ptr_cases = [
                (0, 0, 0, 4096, False),
                (0, 3, 15, 4096, False),
                (1, 2, 7, 4096, False),
                (0, 0, 0, 16384, True),
                (0, 3, 15, 16384, True),
                (1, 2, 7, 16384, True),
            ]
            for i, args in enumerate(ptr_cases):
                got = hdr[i * 4 : (i + 1) * 4]
                self.assertEqual(got, exp_kv_ptrs(*args), f"pbt_fill_slot_kv_q8 mismatch case {i} {args}")

            # 2. Verify q38_pfx_effective_ns_salt separation
            salts = hdr[24:29]
            self.assertEqual(salts[0], 0)
            self.assertEqual(salts[4], 0x1122334455667788)
            self.assertEqual(len(set(salts)), 5, f"effective ns salt collision: {salts}")

            # 3. Verify pr4_pfx_ce_submit_kv_blk 64-DMA NVC3B5 pushbuffers (D2H/H2D x blk 0/5)
            pb_off = 54 * 8
            for idx, (is_h2d, blk_idx) in enumerate(((0, 0), (1, 0), (0, 5), (1, 5))):
                gp_entry = hdr[29 + idx]
                ndwords = (gp_entry >> 42) & 0x1FFFFF
                self.assertEqual(ndwords, 584, f"unexpected PB dwords for idx={idx}")
                self.assertEqual(ndwords * 4, 2336)
                self.assertLessEqual(ndwords * 4, 12288)
                pb = data[pb_off + idx * 2336 : pb_off + (idx + 1) * 2336]
                stage_cur = 0x50000000
                max_seq = 4096
                lb = max_seq * 832
                for fa in range(16):
                    layer_base = 0x10000000 + fa * lb
                    planes = (
                        (layer_base + blk_idx * 32768, 32768),
                        (layer_base + max_seq * 512 + blk_idx * 2048, 2048),
                        (layer_base + max_seq * 544 + blk_idx * 16384, 16384),
                        (layer_base + max_seq * 800 + blk_idx * 2048, 2048),
                    )
                    for p_i, (vram_va, nbytes) in enumerate(planes):
                        off = (fa * 4 + p_i) * 36
                        dws = struct.unpack_from("<9I", pb, off)
                        src_va = (dws[1] << 32) | dws[2]
                        dst_va = (dws[3] << 32) | dws[4]
                        line_len = dws[6]
                        launch = dws[8]
                        self.assertEqual(line_len, nbytes)
                        self.assertEqual(launch, 0x00000182)  # NVC3B5_DMA_1D_NP
                        if is_h2d:
                            self.assertEqual(src_va, stage_cur)
                            self.assertEqual(dst_va, vram_va)
                        else:
                            self.assertEqual(src_va, vram_va)
                            self.assertEqual(dst_va, stage_cur)
                        stage_cur += nbytes
                self.assertEqual(stage_cur - 0x50000000, 16 * 53248)

            # 4a. Verify pbt_build_graph Batched Multi-Slot K8V4 QMDs on both ranks (U=4, ks=[4,4,4,4], B_tot=16)
            (
                k_qonly,
                k_kvw_k8v4,
                k_fav_k8v4,
                k_red_s1,
                k_kvw_q8,
                k_fav_q8,
                k_ms_kvw_q8,
                k_ms_fav_q8,
                k_ms_red,
                k_ms_qk_k8v4,
                k_ms_fav_k8v4,
            ) = hdr[33:44]
            nqmd0, nqmd1 = hdr[44], hdr[45]
            fa_cnt0, fa_cnt1 = hdr[46], hdr[47]
            b1_nqmd0, b1_nqmd1 = hdr[48], hdr[49]
            b1_cnt0, b1_cnt1 = hdr[50], hdr[51]
            qmd_buf_va = (hdr[52], hdr[53])
            self.assertEqual(nqmd0, nqmd1)
            self.assertEqual((fa_cnt0, fa_cnt1), (16, 16))
            self.assertEqual(b1_nqmd0, b1_nqmd1)
            self.assertEqual((b1_cnt0, b1_cnt1), (16, 16))
            self.assertGreater(nqmd0, 300)
            self.assertLess(nqmd0, 3712)
            forbidden_u4 = {k_qonly, k_kvw_k8v4, k_fav_k8v4, k_red_s1, k_kvw_q8, k_fav_q8, k_ms_kvw_q8, k_ms_fav_q8}

            desc_off = 54 * 8 + 4 * 2336
            q_off = desc_off + 2 * 16 * 4 * 64
            for rank in range(2):
                nq = nqmd0 if rank == 0 else nqmd1
                v_center_base = 0x0000000290000000 if rank == 0 else 0x0000000291000000
                qk_ms_list, fav_ms_list, red_ms_list = [], [], []
                for qi in range(nq):
                    rec = struct.unpack_from("<16Q", data, q_off + qi * 128)
                    poff = rec[0]
                    gx, gy = rec[1] & 0xFFFFFFFF, rec[1] >> 32
                    gz, bx = rec[2] & 0xFFFFFFFF, rec[2] >> 32
                    c0 = rec[3:]
                    self.assertNotIn(poff, forbidden_u4, f"forbidden kernel emitted in U=4 K8V4 on rank {rank} qmd {qi}")
                    if poff == k_ms_qk_k8v4:
                        qk_ms_list.append((gx, gy, gz, bx, c0))
                    elif poff == k_ms_fav_k8v4:
                        fav_ms_list.append((gx, gy, gz, bx, c0))
                    elif poff == k_ms_red:
                        red_ms_list.append((gx, gy, gz, bx, c0))
                q_off += nq * 128

                self.assertEqual(len(qk_ms_list), 16)
                self.assertEqual(len(fav_ms_list), 16)
                self.assertEqual(len(red_ms_list), 16)

                for fa in range(16):
                    exp_vc = v_center_base + fa * 2048
                    exp_desc_va = qmd_buf_va[rank] + 0x3A0000 + (fa * 4) * 1024
                    # (a)+(b) k_qk_norm_rope_kv_write_k8v4_ms_sm70: 0x1a0=c0[8]=desc_va, 0x1a8=c0[9]=n_slots, 0x1b0=c0[10]=vc
                    gx, gy, gz, bx, c0 = qk_ms_list[fa]
                    self.assertEqual((gx, gy, gz, bx), (14, 4, 4, 128))
                    self.assertEqual(c0[8], exp_desc_va)
                    self.assertEqual(c0[9] & 0xFFFFFFFF, 4)
                    self.assertEqual(c0[10], exp_vc)
                    # (c) k_fa_verify_hmma_k8v4_ms_sm70: 0x170=c0[2]=desc_va, 0x178=n_slots|sk<<32, 0x180=b_wave
                    gx, gy, gz, bx, c0 = fav_ms_list[fa]
                    self.assertEqual((gx, gy, gz, bx), (2, 40, 4, 384))
                    self.assertEqual(c0[2], exp_desc_va)
                    self.assertEqual(c0[3] & 0xFFFFFFFF, 4)
                    self.assertEqual(c0[3] >> 32, 40)
                    self.assertEqual(c0[4] & 0xFFFFFFFF, 16)
                    # (d) k_flash_decode_q8_0_64_red_ms_sm70: 0x178=c0[3]=desc_va, 0x180=n_slots|sk<<32, 0x188=bw, 0x190=vc
                    gx, gy, gz, bx, c0 = red_ms_list[fa]
                    self.assertEqual((gx, gy, gz, bx), (12, 4, 4, 32))
                    self.assertEqual(c0[3], exp_desc_va)
                    self.assertEqual(c0[4] & 0xFFFFFFFF, 4)
                    self.assertEqual(c0[4] >> 32, 40)
                    self.assertEqual(c0[5] & 0xFFFFFFFF, 16)
                    self.assertEqual(c0[6], exp_vc)

                    # Verify AttnSlotDesc[fa][0..3] exact K8V4 4-plane pointers & offsets
                    for slot in range(4):
                        doff = desc_off + (rank * 16 * 4 + fa * 4 + slot) * 64
                        d = struct.unpack_from("<QQQQQIIIIQ", data, doff)
                        self.assertEqual(d[0:4], exp_kv_ptrs(rank, slot, fa, 4096, True))
                        self.assertEqual(d[5], slot * 4)   # tok_off
                        self.assertEqual(d[6], slot * 4)   # sk_tok_off
                        self.assertEqual(d[8], 4)          # b_slot_imm

            # 4b. Verify B=1 single-slot fast path (.pbg_fa_emit_1_k8v4): 16x3=48 QMDs/GPU + active_sk trim!
            forbidden_b1 = {k_qonly, k_kvw_k8v4, k_kvw_q8, k_fav_q8, k_ms_kvw_q8, k_ms_fav_q8, k_ms_fav_k8v4, k_ms_red}
            for rank in range(2):
                nq = b1_nqmd0 if rank == 0 else b1_nqmd1
                v_center_base = 0x0000000290000000 if rank == 0 else 0x0000000291000000
                qk1_list, fav1_list, red1_list = [], [], []
                for qi in range(nq):
                    rec = struct.unpack_from("<16Q", data, q_off + qi * 128)
                    poff = rec[0]
                    gx, gy = rec[1] & 0xFFFFFFFF, rec[1] >> 32
                    gz, bx = rec[2] & 0xFFFFFFFF, rec[2] >> 32
                    c0 = rec[3:]
                    self.assertNotIn(poff, forbidden_b1, f"forbidden kernel emitted in B=1 K8V4 on rank {rank} qmd {qi}")
                    if poff == k_ms_qk_k8v4:
                        qk1_list.append((gx, gy, gz, bx, c0))
                    elif poff == k_fav_k8v4:
                        fav1_list.append((gx, gy, gz, bx, c0))
                    elif poff == k_red_s1:
                        red1_list.append((gx, gy, gz, bx, c0))
                q_off += nq * 128

                self.assertEqual(len(qk1_list), 16)
                self.assertEqual(len(fav1_list), 16)
                self.assertEqual(len(red1_list), 16)
                for fa in range(16):
                    exp_vc = v_center_base + fa * 2048
                    exp_ptrs = exp_kv_ptrs(rank, 0, fa, 4096, True)
                    gx, gy, gz, bx, c0 = qk1_list[fa]
                    self.assertEqual((gx, gy, gz, bx), (14, 1, 1, 128))
                    self.assertEqual(c0[9] & 0xFFFFFFFF, 1)
                    self.assertEqual(c0[10], exp_vc)
                    gx, gy, gz, bx, c0 = fav1_list[fa]
                    self.assertEqual((gx, gy, gz, bx), (2, 40, 1, 384))
                    self.assertEqual(c0[2:6], exp_ptrs)
                    self.assertEqual(c0[7] & 0xFFFFFFFF, 40)
                    gx, gy, gz, bx, c0 = red1_list[fa]
                    self.assertEqual((gx, gy, gz, bx), (12, 1, 1, 32))
                    self.assertEqual(c0[4] & 0xFFFFFFFF, 40)
                    self.assertEqual(c0[6], exp_vc)


if __name__ == "__main__":
    unittest.main()
