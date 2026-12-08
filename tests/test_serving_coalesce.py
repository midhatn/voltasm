"""Pure-CPU native x86-64 static ELF unit tests for multi-agent serving safety
and in-flight prefill coalescing (serving_safety.inc, prefix_cache_x86.inc,
and live loopback TCP HTTP 400 context_over_budget with http_openai.inc):

  1. /proc/meminfo parser (MemAvailable, MemFree+Cached+Buffers fallback,
     huge multi-TB values, uint64 overflow saturation, CRLF/tabs/EOF,
     malformed inputs, temp-file & live /proc/meminfo syscalls) and
     overflow-safe host-RAM admission (pass/fail/exact boundary/reserve).
  2. Typed OpenAI context_over_budget HTTP 400 JSON emitter (strict RFC-8259
     parsing & escaping, exact integer types/fields, truncation canary guard,
     and live loopback TCP HTTP/1.1 400 verification via http_openai.inc).
  3. --pc-evict-only & --pc-min-tokens policy gate (release skipped when ON,
     evict below min skipped, evict extending skipped, evict diverging >= min
     dumps, coalescing checkpoint always dumps, default OFF unchanged).
  4. Smart VRAM-overflow auto --embed-host threshold (short-ctx 73.8% stays
     OFF, 256K long-ctx triggers ON when host RAM suffices and skips cleanly
     when low RAM or reserved by --prefix-cache, explicit on/off overrides,
     small unresized BAR1 <4 GiB guard, uint64 sum saturation).
  5. In-flight prefill coalescing state machine (match >=1024 held & woken on
     sorted deduplicated checkpoint plan, identical prompt l=len-1 clamp,
     <1024 bypassed, already-cached >= l bypassed, leader-passed bypassed,
     salt mismatch bypassed, multimodal bypassed, 30 s timeout & non-monotonic
     clock guard, disconnect callback & explicit cancel with orphan ckpt
     pruning, anti-rehold ring & wraparound + keep-alive gen reuse, max 16
     full queue safe fallthrough, coal_end_prefill abort drain).
  6. Read-only pfx_peek_longest_len & PFX_SLF_COALESCE in prefix_cache_x86.inc
     (exact match length without mutating hits/misses/hit_count/LRU).
"""
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import struct
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
NASM_BIN = os.environ.get("NASM") or shutil.which("nasm")
LD_BIN = os.environ.get("LD") or shutil.which("ld")
HAS_BUILD_TOOLS = bool(IS_LINUX_X64 and NASM_BIN and LD_BIN)


def _db_bytes(label: str, data: bytes) -> str:
    if not data:
        return f"{label}: db 0\n{label}_len equ 0\n"
    chunks = []
    for i in range(0, len(data), 16):
        vals = ",".join(str(b) for b in data[i : i + 16])
        chunks.append(f"    db {vals}")
    return f"{label}:\n" + "\n".join(chunks) + f"\n{label}_len equ ($ - {label})\n"


def _run_cmd_checked(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"command failed ({r.returncode}): {cmd}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}")
    return r


def _build_and_run_nasm(tdp: Path, name: str, asm_src: str, args=(), timeout: float = 15.0):
    asm_path = tdp / f"{name}.asm"
    obj_path = tdp / f"{name}.o"
    exe_path = tdp / name
    asm_path.write_text(asm_src, encoding="utf-8", newline="\n")
    _run_cmd_checked(
        [
            NASM_BIN,
            "-Werror",
            "-f",
            "elf64",
            f"-I{REPO_ROOT / 'engine/runtime'}",
            f"-I{REPO_ROOT / 'engine/qwen38'}",
            f"-I{REPO_ROOT / 'engine/driver'}",
            "-o",
            str(obj_path),
            str(asm_path),
        ]
    )
    _run_cmd_checked(
        [
            LD_BIN,
            "-static",
            "-nostdlib",
            "-z",
            "noexecstack",
            "-o",
            str(exe_path),
            str(obj_path),
        ]
    )
    return subprocess.run(
        [str(exe_path), *[str(a) for a in args]],
        capture_output=True,
        timeout=timeout,
    )


def _build_nasm_only(tdp: Path, name: str, asm_src: str) -> Path:
    asm_path = tdp / f"{name}.asm"
    obj_path = tdp / f"{name}.o"
    exe_path = tdp / name
    asm_path.write_text(asm_src, encoding="utf-8", newline="\n")
    subprocess.run(
        [
            NASM_BIN,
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
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            LD_BIN,
            "-static",
            "-nostdlib",
            "-z",
            "noexecstack",
            "-o",
            str(exe_path),
            str(obj_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return exe_path


@unittest.skipUnless(HAS_BUILD_TOOLS, "requires Linux x86-64 with nasm and ld")
class TestServingSafetyAndCoalescing(unittest.TestCase):
    def test_meminfo_parser_and_host_ram_admission(self):
        cases = [
            # (name, raw_bytes, expect_rc, expect_kib)
            (
                "avail_present",
                b"MemTotal:       131072000 kB\nMemFree:         10000000 kB\n"
                b"MemAvailable:   123653556 kB\nBuffers:           368684 kB\n"
                b"Cached:          25961232 kB\n",
                0,
                123653556,
            ),
            (
                "avail_crlf_tabs_no_nl",
                b"MemTotal:\t65536000 kB\r\nMemAvailable:\t  42000000   KB  ",
                0,
                42000000,
            ),
            (
                "avail_bare_number",
                b"MemAvailable: 8388608\n",
                0,
                8388608,
            ),
            (
                "fallback_free_cached_buffers",
                b"MemTotal:       65536000 kB\nMemFree:        10000000 kB\n"
                b"Buffers:         1500000 kB\nSwapCached:     99999999 kB\n"
                b"Cached:          8500000 kB\n",
                0,
                20000000,
            ),
            (
                "fallback_free_only",
                b"MemFree: 4096000 kB\n",
                0,
                4096000,
            ),
            (
                "fallback_free_cached_only",
                b"MemFree: 2048000 kB\nCached: 1024000 kB\n",
                0,
                3072000,
            ),
            (
                "huge_16tb",
                b"MemAvailable: 17179869184 kB\n",
                0,
                17179869184,
            ),
            (
                "u64_parse_saturate",
                b"MemAvailable: 99999999999999999999999999 kB\n",
                0,
                (1 << 64) - 1,
            ),
            (
                "fallback_sum_saturate",
                b"MemFree: 18446744073709551610 kB\nCached: 100 kB\nBuffers: 50 kB\n",
                0,
                (1 << 64) - 1,
            ),
            (
                "malformed_avail_falls_back_to_free",
                b"MemAvailable: bogus kB\nMemFree: 5000000 kB\nCached: 2000000 kB\n",
                0,
                7000000,
            ),
            (
                "empty",
                b"",
                -1,
                0,
            ),
            (
                "no_digits",
                b"MemAvailable:    kB\n",
                -1,
                0,
            ),
            (
                "trailing_alpha_attached",
                b"MemAvailable: 12345abc\n",
                -1,
                0,
            ),
            (
                "unknown_unit",
                b"MemAvailable: 12345 MB\n",
                -1,
                0,
            ),
            (
                "unrelated_keys_only",
                b"SwapTotal: 1000000 kB\nSwapCached: 500000 kB\nCached: 1000000 kB\n",
                -1,
                0,
            ),
            (
                "duplicate_first_wins",
                b"MemAvailable: 1111111 kB\nMemAvailable: 9999999 kB\n",
                0,
                1111111,
            ),
        ]

        rodata_parts = []
        table_parts = []
        for idx, (_, raw, _, _) in enumerate(cases):
            rodata_parts.append(_db_bytes(f"tc_{idx}", raw))
            table_parts.append(f"    dq tc_{idx}, tc_{idx}_len")

        asm_src = (
            "bits 64\ndefault rel\n"
            '%include "serving_safety.inc"\n'
            "global _start\n"
            "section .rodata\n"
            + "".join(rodata_parts)
            + "align 8\ncase_tbl:\n"
            + "\n".join(table_parts)
            + f"\nCASE_CNT equ {len(cases)}\n"
            + 's_nofile: db "/nonexistent_voltasm_meminfo_xyz", 0\n'
            + r"""
section .bss
alignb 8
out_buf:    resq 128

section .text
_start:
    mov     r15, [rsp]                      ; argc
    lea     r14, [rsp + 8]                  ; argv
    lea     r12, [rel out_buf]
    xor     ebx, ebx
.lp:
    cmp     ebx, CASE_CNT
    jae     .null_checks
    mov     eax, ebx
    shl     eax, 4
    lea     rcx, [rel case_tbl]
    mov     rdi, [rcx + rax]
    mov     rsi, [rcx + rax + 8]
    lea     rdx, [r12 + 8]
    call    meminfo_parse_buf
    movsxd  rax, eax
    mov     [r12], rax
    add     r12, 16
    inc     ebx
    jmp     .lp

.null_checks:
    ; NULL buf check -> rc = -1, out = 0
    xor     edi, edi
    mov     esi, 10
    lea     rdx, [r12 + 8]
    mov     qword [rdx], 12345
    call    meminfo_parse_buf
    movsxd  rax, eax
    mov     [r12], rax
    add     r12, 16

    ; Read temp meminfo file passed as argv[1]
    mov     rdi, [r14 + 8]
    lea     rsi, [r12 + 8]
    call    meminfo_read_avail_mib
    movsxd  rax, eax
    mov     [r12], rax
    add     r12, 16

    ; Read nonexistent file -> rc = -1, out = 0
    lea     rdi, [rel s_nofile]
    lea     rsi, [r12 + 8]
    mov     qword [rsi], 777
    call    meminfo_read_avail_mib
    movsxd  rax, eax
    mov     [r12], rax
    add     r12, 16

    ; Read live /proc/meminfo (rdi = NULL default)
    xor     edi, edi
    lea     rsi, [r12 + 8]
    call    meminfo_read_avail_mib
    movsxd  rax, eax
    mov     [r12], rax
    add     r12, 16

    ; Admission checks (8 results written as u64s)
    ; 1. exact boundary: 10000 - 1536 == 8464 -> 1
    mov     rdi, 10000
    mov     rsi, 1536
    mov     rdx, 8464
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8
    ; 2. 1 MiB over: 10000 - 1536 < 8465 -> 0
    mov     rdi, 10000
    mov     rsi, 1536
    mov     rdx, 8465
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8
    ; 3. avail < reserve (no unsigned underflow!): 1000 < 1536, req=1 -> 0
    mov     rdi, 1000
    mov     rsi, 1536
    mov     rdx, 1
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8
    ; 4. req == 0 always admitted even if avail < reserve -> 1
    mov     rdi, 100
    mov     rsi, 1536
    xor     edx, edx
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8
    ; 5. zero reserve: 8192 - 0 >= 8192 -> 1
    mov     rdi, 8192
    xor     esi, esi
    mov     rdx, 8192
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8
    ; 6. huge multi-TB: 16_000_000 MiB - 1536 >= 15_000_000 -> 1
    mov     rdi, 16000000
    mov     rsi, 1536
    mov     rdx, 15000000
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8
    ; 7. UINT64_MAX request denied -> 0
    mov     rdi, 128000
    mov     rsi, 1536
    mov     rdx, -1
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8
    ; 8. explicit 200000 MiB on 120755 MiB host -> 0
    mov     rdi, 120755
    mov     rsi, 1536
    mov     rdx, 200000
    call    mem_admit_host_mib
    mov     [r12], rax
    add     r12, 8

    ; Write out_buf to stdout
    lea     rsi, [rel out_buf]
    mov     rdx, r12
    sub     rdx, rsi
    mov     eax, 1                          ; SYS_write
    mov     edi, 1
    syscall
    mov     eax, 60                         ; SYS_exit
    xor     edi, edi
    syscall
"""
        )

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tmp_mi = tdp / "fake_meminfo"
            tmp_mi.write_text(
                "MemTotal:       32768000 kB\n"
                "MemFree:         2097152 kB\n"
                "Buffers:          524288 kB\n"
                "Cached:          1048576 kB\n",
                encoding="utf-8",
            )
            res = _build_and_run_nasm(tdp, "t_meminfo", asm_src, args=[tmp_mi])
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout

            off = 0
            for name, _, exp_rc, exp_kib in cases:
                rc, val = struct.unpack_from("<qQ", out, off)
                off += 16
                self.assertEqual(rc, exp_rc, f"case {name}: rc={rc} != {exp_rc}")
                self.assertEqual(val, exp_kib, f"case {name}: val={val} != {exp_kib}")

            rc_null, val_null = struct.unpack_from("<qQ", out, off)
            off += 16
            self.assertEqual((rc_null, val_null), (-1, 0))

            rc_tmp, mib_tmp = struct.unpack_from("<qQ", out, off)
            off += 16
            # (2097152 + 524288 + 1048576) KiB = 3670016 KiB = 3584 MiB
            self.assertEqual((rc_tmp, mib_tmp), (0, 3584))

            rc_no, mib_no = struct.unpack_from("<qQ", out, off)
            off += 16
            self.assertEqual((rc_no, mib_no), (-1, 0))

            rc_live, mib_live = struct.unpack_from("<qQ", out, off)
            off += 16
            self.assertEqual(rc_live, 0)
            self.assertGreater(mib_live, 0)

            admit = struct.unpack_from("<8Q", out, off)
            self.assertEqual(admit, (1, 0, 0, 1, 1, 1, 0, 0))

    def test_context_over_budget_json_and_live_tcp_400(self):
        # 1. Pure JSON emitter + strict RFC-8259 escaping + overflow canary guard
        tricky_param = b'msg"\\a\nb\rc\td\x08e\x0cf\x01\x1fg\x00'
        asm_json = (
            "bits 64\ndefault rel\n"
            '%include "serving_safety.inc"\n'
            "global _start\n"
            "section .rodata\n"
            + 'p_prompt: db "prompt", 0\n'
            + _db_bytes("p_tricky", tricky_param)
            + r"""
section .bss
alignb 16
buf_a:      resb 1024
buf_b:      resb 1024
buf_c:      resb 1024
buf_small:  resb 512
canary_ok:  resq 1

section .text
emit_rec:
    ; rdi = rc (i64), rsi = ptr, rdx = len (if rc>0)
    push    rsi
    push    rdx
    sub     rsp, 8
    mov     [rsp], rdi
    mov     eax, 1
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 8
    syscall
    add     rsp, 8
    pop     rdx
    pop     rsi
    test    rdx, rdx
    jle     .dn
    mov     eax, 1
    mov     edi, 1
    syscall
.dn:
    ret

_start:
    ; Record 1: default param (NULL -> "messages"), P=5000, M=4096, S=1
    lea     rdi, [rel buf_a]
    mov     esi, 1024
    mov     edx, 5000
    mov     ecx, 4096
    mov     r8d, 1
    xor     r9d, r9d
    call    http_format_ctx_over_budget_json
    mov     r12, rax                        ; save exact length!
    mov     rdi, rax
    lea     rsi, [rel buf_a]
    mov     rdx, rax
    call    emit_rec

    ; Record 2: param="prompt", P=4096, M=4096 (excess=0), S=4
    lea     rdi, [rel buf_b]
    mov     esi, 1024
    mov     edx, 4096
    mov     ecx, 4096
    mov     r8d, 4
    lea     r9, [rel p_prompt]
    call    http_format_ctx_over_budget_json
    mov     rdi, rax
    lea     rsi, [rel buf_b]
    mov     rdx, rax
    call    emit_rec

    ; Record 3: tricky escaped param + huge 64-bit numbers
    lea     rdi, [rel buf_c]
    mov     esi, 1024
    mov     rdx, 5000000000
    mov     rcx, 262144
    mov     r8d, 16
    lea     r9, [rel p_tricky]
    call    http_format_ctx_over_budget_json
    mov     rdi, rax
    lea     rsi, [rel buf_c]
    mov     rdx, rax
    call    emit_rec

    ; Record 4: exact-fit cap == r12 with canary byte at buf_small[r12] == 0xA5
    lea     rdi, [rel buf_small]
    mov     byte [rdi + r12], 0xA5
    mov     rsi, r12
    mov     edx, 5000
    mov     ecx, 4096
    mov     r8d, 1
    xor     r9d, r9d
    call    http_format_ctx_over_budget_json
    lea     rcx, [rel buf_small]
    cmp     byte [rcx + r12], 0xA5
    jne     .fail
    mov     rdi, rax
    xor     esi, esi
    xor     edx, edx
    call    emit_rec

    ; Record 5: off-by-one cap == r12 - 1 must return -1 and preserve canary at [r12 - 1]
    lea     rdi, [rel buf_small]
    mov     byte [rdi + r12 - 1], 0x5A
    lea     rsi, [r12 - 1]
    mov     edx, 5000
    mov     ecx, 4096
    mov     r8d, 1
    xor     r9d, r9d
    call    http_format_ctx_over_budget_json
    lea     rcx, [rel buf_small]
    cmp     byte [rcx + r12 - 1], 0x5A
    jne     .fail
    mov     rdi, rax
    xor     esi, esi
    xor     edx, edx
    call    emit_rec

    ; Record 6: NULL dst -> -1
    xor     edi, edi
    mov     esi, 1024
    mov     edx, 5000
    mov     ecx, 4096
    mov     r8d, 1
    xor     r9d, r9d
    call    http_format_ctx_over_budget_json
    mov     rdi, rax
    xor     esi, esi
    xor     edx, edx
    call    emit_rec

    mov     eax, 60
    xor     edi, edi
    syscall
.fail:
    mov     eax, 60
    mov     edi, 42
    syscall
"""
        )

        # 2. Live loopback TCP HTTP/1.1 400 test with real http_openai.inc + serving_safety.inc
        asm_tcp = r"""
bits 64
default rel
%include "http_openai.inc"
%include "serving_safety.inc"
global _start

section .rodata
s_model:    db "voltasm-test", 0
s_msgs:     db "messages", 0
s_prompt:   db "prompt", 0
s_nl:       db 10

section .bss
alignb 64
g_cfg:      resb HCFG_SIZE
g_srv:      resb HSRV_SIZE
g_req:      resb HREQ_SIZE
g_resp:     resb 1536
g_pbuf:     resb 16

section .text
_start:
    cld
    lea     rdi, [rel g_cfg]
    xor     eax, eax
    mov     ecx, HCFG_SIZE / 8
    rep     stosq
    mov     dword [rel g_cfg + HCFG_BIND_IPV4_BE], HTTP_LOOPBACK_BE
    mov     word  [rel g_cfg + HCFG_PORT], 0
    mov     word  [rel g_cfg + HCFG_MAX_CONNS], 8
    mov     qword [rel g_cfg + HCFG_MAX_BODY_BYTES], 65536
    mov     dword [rel g_cfg + HCFG_HDR_TIMEOUT_MS], 5000
    mov     dword [rel g_cfg + HCFG_BODY_TIMEOUT_MS], 5000
    lea     rax, [rel s_model]
    mov     [rel g_cfg + HCFG_MODEL_ID_PTR], rax
    mov     dword [rel g_cfg + HCFG_MODEL_ID_LEN], 12

    lea     rdi, [rel g_srv]
    lea     rsi, [rel g_cfg]
    call    http_server_init
    test    eax, eax
    js      .err

    ; Print ephemeral bound port as u16 little-endian? Use ASCII decimal + '\n'
    movzx   eax, word [rel g_srv + HSRV_BOUND_PORT]
    lea     rdi, [rel g_pbuf + 15]
    mov     byte [rdi], 10
    mov     ecx, 10
.pd:
    dec     rdi
    xor     edx, edx
    div     ecx
    add     dl, '0'
    mov     [rdi], dl
    test    eax, eax
    jnz     .pd
    lea     rdx, [rel g_pbuf + 16]
    sub     rdx, rdi
    mov     rsi, rdi
    mov     eax, 1
    mov     edi, 1
    syscall

    xor     r12d, r12d                      ; served count (expect 2 requests)
.loop:
    cmp     r12d, 2
    jae     .drain
    lea     rdi, [rel g_srv]
    mov     esi, 50
    call    http_server_poll_once
    lea     rdi, [rel g_srv]
    lea     rsi, [rel g_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .loop

    ; Send typed HTTP 400 context_over_budget response
    lea     r9, [rel s_msgs]
    lea     rax, [rel s_prompt]
    cmp     dword [rel g_req + HREQ_ENDPOINT], HTTP_EP_COMPLETIONS
    cmove   r9, rax
    lea     rdi, [rel g_resp]
    mov     esi, 1536
    mov     edx, 9001
    mov     ecx, 4096
    mov     r8d, 2
    call    http_format_ctx_over_budget_resp
    test    rax, rax
    jle     .err
    mov     r13, rax

    mov     ebx, [rel g_req + HREQ_CONN_IDX]
    lea     rdi, [rel g_srv]
    mov     esi, ebx
    call    _http_conn_ptr
    mov     r14, rax
    inc     qword [rel g_srv + HSRV_TOTAL_BAD_REQS]
    xor     eax, eax
    mov     [r14 + HC_KEEP_ALIVE], eax
    mov     [r14 + HC_TX_LEN], rax
    mov     [r14 + HC_TX_SENT], rax
    mov     dword [r14 + HC_STATE], HCONN_WRITE_RESP
    mov     rdi, r14
    lea     rsi, [rel g_resp]
    mov     rdx, r13
    call    _http_tx_append
    lea     rdi, [rel g_srv]
    mov     rsi, r14
    mov     edx, ebx
    call    _http_conn_flush_tx
    inc     r12d
    jmp     .loop

.drain:
    lea     rdi, [rel g_srv]
    mov     esi, 20
    call    http_server_poll_once
    cmp     qword [rel g_srv + HSRV_TOTAL_BAD_REQS], 2
    jne     .err
    lea     rdi, [rel g_srv]
    call    http_server_destroy
    mov     eax, 60
    xor     edi, edi
    syscall
.err:
    mov     eax, 60
    mov     edi, 1
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            res = _build_and_run_nasm(tdp, "t_cob_json", asm_json)
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            off = 0
            (n1,) = struct.unpack_from("<q", out, off)
            off += 8
            j1 = json.loads(out[off : off + n1].decode("utf-8"))
            off += n1
            e1 = j1["error"]
            self.assertEqual(e1["type"], "context_over_budget")
            self.assertEqual(e1["code"], "context_length_exceeded")
            self.assertEqual(e1["param"], "messages")
            for k, v in (
                ("prompt_tokens", 5000),
                ("max_context_tokens", 4096),
                ("excess_tokens", 904),
                ("active_slots", 1),
            ):
                self.assertIs(type(e1[k]), int)
                self.assertEqual(e1[k], v)

            (n2,) = struct.unpack_from("<q", out, off)
            off += 8
            e2 = json.loads(out[off : off + n2].decode("utf-8"))["error"]
            off += n2
            self.assertEqual(e2["param"], "prompt")
            self.assertEqual(e2["excess_tokens"], 0)
            self.assertEqual(e2["active_slots"], 4)

            (n3,) = struct.unpack_from("<q", out, off)
            off += 8
            e3 = json.loads(out[off : off + n3].decode("utf-8"))["error"]
            off += n3
            self.assertEqual(e3["param"], 'msg"\\a\nb\rc\td\x08e\x0cf\x01\x1fg')
            self.assertEqual(e3["prompt_tokens"], 5000000000)
            self.assertEqual(e3["max_context_tokens"], 262144)
            self.assertEqual(e3["excess_tokens"], 5000000000 - 262144)
            self.assertEqual(e3["active_slots"], 16)

            rc_exact, rc_short, rc_null = struct.unpack_from("<qqq", out, off)
            self.assertEqual(rc_exact, n1)
            self.assertEqual(rc_short, -1)
            self.assertEqual(rc_null, -1)

            # Live loopback TCP test
            srv_exe = _build_nasm_only(tdp, "t_cob_tcp", asm_tcp)
            proc = subprocess.Popen(
                [str(srv_exe)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                port_line = proc.stdout.readline().decode("ascii").strip()
                port = int(port_line)
                for path, payload, exp_param in (
                    (
                        "/v1/chat/completions",
                        b'{"model":"voltasm-test","messages":[{"role":"user","content":"hi"}]}',
                        "messages",
                    ),
                    (
                        "/v1/completions",
                        b'{"model":"voltasm-test","prompt":"hi"}',
                        "prompt",
                    ),
                ):
                    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
                        req = (
                            f"POST {path} HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{port}\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {len(payload)}\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("ascii") + payload
                        s.sendall(req)
                        chunks = []
                        while True:
                            d = s.recv(4096)
                            if not d:
                                break
                            chunks.append(d)
                        raw_resp = b"".join(chunks)
                    hdr_b, body_b = raw_resp.split(b"\r\n\r\n", 1)
                    hdr = hdr_b.decode("ascii")
                    self.assertTrue(hdr.startswith("HTTP/1.1 400 Bad Request\r\n"), hdr)
                    self.assertIn("Content-Type: application/json\r\n", hdr)
                    self.assertIn(f"Content-Length: {len(body_b)}", hdr)
                    err = json.loads(body_b.decode("utf-8"))["error"]
                    self.assertEqual(err["type"], "context_over_budget")
                    self.assertEqual(err["code"], "context_length_exceeded")
                    self.assertEqual(err["param"], exp_param)
                    self.assertEqual(err["prompt_tokens"], 9001)
                    self.assertEqual(err["max_context_tokens"], 4096)
                    self.assertEqual(err["excess_tokens"], 4905)
                    self.assertEqual(err["active_slots"], 2)
                rc = proc.wait(timeout=5.0)
                self.assertEqual(rc, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

    def test_pc_evict_only_and_min_tokens_policy(self):
        # (evict_only, reason, held, min_toks, common_prefix, expected)
        cases = [
            # Default OFF (0): release always dumps when held > 0 (100% existing behavior)
            (0, 0, 0, 1024, 0, 0),
            (0, 0, 1, 1024, 0, 1),
            (0, 0, 20, 1024, 0, 1),
            (0, 0, 512, 1024, 512, 1),
            (0, 0, 4096, 1024, 0, 1),
            (0, 1, 4096, 1024, 0, 0),  # evict skipped when default release already saves
            (0, 2, 1024, 2048, 0, 1),  # coalesce always dumps when held > 0
            (0, 2, 0, 1024, 0, 0),
            # Evict-only ON (1): release ALWAYS skipped (0 ms/turn steady-state DMA tax)
            (1, 0, 20, 1024, 0, 0),
            (1, 0, 1024, 1024, 0, 0),
            (1, 0, 16384, 1024, 0, 0),
            # Evict-only ON (1): extending session (common >= held) skipped
            (1, 1, 2048, 1024, 2048, 0),
            (1, 1, 2048, 1024, 4096, 0),
            # Evict-only ON (1): diverging eviction below min_tokens skipped
            (1, 1, 0, 1024, 0, 0),
            (1, 1, 1023, 1024, 0, 0),
            (1, 1, 2047, 2048, 512, 0),
            # Evict-only ON (1): diverging eviction >= min_tokens dumps!
            (1, 1, 1024, 1024, 0, 1),
            (1, 1, 1024, 1024, 1023, 1),
            (1, 1, 8192, 1024, 4096, 1),
            (1, 1, 2048, 2048, 2047, 1),
            # Custom min_tokens == 0
            (1, 1, 1, 0, 0, 1),
            (1, 1, 0, 0, 0, 0),
            # Coalescing checkpoint still dumps under --pc-evict-only!
            (1, 2, 1024, 4096, 0, 1),
        ]
        rows = "\n".join(f"    dd {a}, {b}, {c}, {d}, {e}" for a, b, c, d, e, _ in cases)
        asm_src = (
            "bits 64\ndefault rel\n"
            '%include "serving_safety.inc"\n'
            "global _start\n"
            "section .rodata\nalign 4\ncases:\n"
            + rows
            + f"\nNCASES equ {len(cases)}\n"
            + r"""
section .bss
out:    resd 64
section .text
_start:
    xor     ebx, ebx
    lea     r12, [rel cases]
    lea     r13, [rel out]
.lp:
    cmp     ebx, NCASES
    jae     .done
    imul    rax, rbx, 20
    mov     edi, [r12 + rax + 0]
    mov     esi, [r12 + rax + 4]
    mov     edx, [r12 + rax + 8]
    mov     ecx, [r12 + rax + 12]
    mov     r8d, [r12 + rax + 16]
    call    pc_evict_policy_should_dump
    mov     [r13 + rbx*4], eax
    inc     ebx
    jmp     .lp
.done:
    mov     eax, 1
    mov     edi, 1
    mov     rsi, r13
    mov     edx, NCASES * 4
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        )
        with tempfile.TemporaryDirectory() as td:
            res = _build_and_run_nasm(Path(td), "t_pceo", asm_src)
            self.assertEqual(res.returncode, 0, res.stderr)
            got = struct.unpack(f"<{len(cases)}i", res.stdout)
            for idx, (case, g) in enumerate(zip(cases, got)):
                self.assertEqual(g, case[5], f"case[{idx}] {case[:5]}: got={g}, exp={case[5]}")

    def test_smart_auto_embed_host_threshold(self):
        # (name, w, kv, scr, vram, margin, avail, resv, embd, explicit, expected)
        cases = [
            # Short-ctx Diamond 11.8 GiB / 16 GiB (73.8% > 65%!) MUST stay OFF!
            ("diamond_4k_73pct", 11400, 200, 483, 16384, 512, 120000, 1536, 1384, 0, 0),
            # Exact boundary: 15872 == 16384 - 512 -> OFF
            ("exact_limit_off", 11400, 4000, 472, 16384, 512, 120000, 1536, 1384, 0, 0),
            # 1 MiB past boundary: 15873 > 15872 -> ON (auto)
            ("one_over_on", 11400, 4000, 473, 16384, 512, 120000, 1536, 1384, 0, 1),
            # Default margin (0 -> 512) and default embd (0 -> 1384)
            ("defaults_256k_on", 11400, 4480, 438, 16384, 0, 120000, 1536, 0, 0, 1),
            # 256K Q8_0_64 long-ctx with LOW host RAM -> graceful skip (-1)
            ("256k_low_ram_skip", 11400, 4480, 438, 16384, 512, 2500, 1536, 1384, 0, -1),
            # 256K where host RAM is committed to explicit --prefix-cache -> skip (-1)
            ("256k_pfx_reserve_skip", 11400, 4480, 438, 16384, 512, 120000, 119536, 1384, 0, -1),
            # Exact RAM boundary for auto enable: 2920 - 1536 == 1384 -> ON (1)
            ("ram_exact_on", 11400, 4480, 438, 16384, 512, 2920, 1536, 1384, 0, 1),
            # 1 MiB short on RAM: 2919 - 1536 == 1383 < 1384 -> SKIP (-1)
            ("ram_short_skip", 11400, 4480, 438, 16384, 512, 2919, 1536, 1384, 0, -1),
            # Explicit --no-embed-host overrides VRAM overflow -> OFF (0)
            ("explicit_no", 11400, 4480, 438, 16384, 512, 120000, 1536, 1384, -1, 0),
            # Explicit --embed-host on short-ctx -> EXPLICIT (2)
            ("explicit_yes", 11400, 200, 374, 16384, 512, 120000, 1536, 1384, 1, 2),
            # Small unresized 256 MiB PCIe BAR1 guard -> OFF (0)
            ("small_bar1_256m", 11400, 200, 374, 256, 512, 120000, 1536, 1384, 0, 0),
            ("small_bar1_2048m", 11400, 200, 374, 2048, 512, 120000, 1536, 1384, 0, 0),
            # 32 GiB GPU stays OFF at 256K Q8 (16.3 GiB), turns ON at 32.5 GiB
            ("v100_32g_fits", 11400, 4480, 438, 32768, 512, 120000, 1536, 1384, 0, 0),
            ("v100_32g_overflow", 11400, 20600, 500, 32768, 512, 120000, 1536, 1384, 0, 1),
            # u64 saturation in weights + kv + scratch (no wrap to small number!)
            ("u64_sum_saturate", (1 << 64) - 10, 100, 50, 16384, 512, 120000, 1536, 1384, 0, 1),
        ]
        blob = b"".join(
            struct.pack("<QQQQQQQIi", w, kv, scr, vram, margin, avail, resv, embd, exp_m)
            for _, w, kv, scr, vram, margin, avail, resv, embd, exp_m, _ in cases
        )
        asm_src = (
            "bits 64\ndefault rel\n"
            '%include "serving_safety.inc"\n'
            "global _start\n"
            "section .rodata\nalign 8\n"
            + _db_bytes("params_blob", blob)
            + f"NCASES equ {len(cases)}\n"
            + r"""
section .bss
out:    resd 64
section .text
_start:
    xor     ebx, ebx
    lea     r12, [rel params_blob]
    lea     r13, [rel out]
.lp:
    cmp     ebx, NCASES
    jae     .done
    mov     rax, rbx
    shl     rax, 6                          ; * 64 (AEP_SIZE)
    lea     rdi, [r12 + rax]
    call    mem_should_auto_embed_host
    mov     [r13 + rbx*4], eax
    inc     ebx
    jmp     .lp
.done:
    mov     eax, 1
    mov     edi, 1
    mov     rsi, r13
    mov     edx, NCASES * 4
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        )
        with tempfile.TemporaryDirectory() as td:
            res = _build_and_run_nasm(Path(td), "t_auto_embd", asm_src)
            self.assertEqual(res.returncode, 0, res.stderr)
            got = struct.unpack(f"<{len(cases)}i", res.stdout)
            for (name, *_, exp), g in zip(cases, got):
                self.assertEqual(g, exp, f"case {name}: got={g}, exp={exp}")

    def test_inflight_prefill_coalescing_state_machine(self):
        asm_src = r"""
bits 64
default rel
%include "serving_safety.inc"
global _start

section .bss
alignb 64
ctx:        resb CCTX_SIZE
try_p:      resb CTRY_SIZE
pay_in:     resb COAL_PAYLOAD_BYTES
pay_out:    resb COAL_PAYLOAD_BYTES
meta_out:   resd 4
tok_a:      resd 4096
tok_b:      resd 4096
disc_mask:  resq 1                          ; bit conn_idx = 1 -> disconnected

section .text
fail_code:
    ; edi = step code
    mov     eax, 60
    syscall

; Callback: is_active(edi=conn_idx, esi=conn_gen, rdx=ud) -> 1 active, 0 disconnected
is_active_cb:
    mov     rax, [rel disc_mask]
    mov     ecx, edi
    bt      rax, rcx
    jc      .dead
    mov     eax, 1
    ret
.dead:
    xor     eax, eax
    ret

; Helper: fill tok_b matching tok_a for edi tokens, diverging at edi..esi-1
make_tok_b:
    xor     ecx, ecx
    lea     r8, [rel tok_a]
    lea     r9, [rel tok_b]
.lp:
    cmp     ecx, esi
    jae     .dn
    mov     eax, [r8 + rcx*4]
    cmp     ecx, edi
    jb      .st
    xor     eax, 0x100000
.st:
    mov     [r9 + rcx*4], eax
    inc     ecx
    jmp     .lp
.dn:
    ret

; Helper: init try_p(edi=cidx, esi=cgen, edx=reqid, ecx=tok_len, r8d=have_cached, r9=now_ns)
set_try:
    lea     rax, [rel try_p]
    mov     [rax + CTRY_CONN_IDX], edi
    mov     [rax + CTRY_CONN_GEN], esi
    mov     [rax + CTRY_REQ_ID], edx
    mov     [rax + CTRY_TOK_LEN], ecx
    lea     r10, [rel tok_b]
    mov     [rax + CTRY_TOKS_PTR], r10
    mov     qword [rax + CTRY_NS_SALT], 0
    mov     [rax + CTRY_HAVE_CACHED], r8d
    mov     dword [rax + CTRY_IS_MULTIMODAL], 0
    mov     [rax + CTRY_NOW_NS], r9
    ; Stamp distinctive payload pattern (first & last u32 = req_id ^ 0x5A000000)
    lea     r10, [rel pay_in]
    mov     r11d, edx
    or      r11d, 0x5A000000
    mov     [r10], r11d
    mov     [r10 + 156], r11d
    mov     [rax + CTRY_PAYLOAD_PTR], r10
    ret

_start:
    ; Fill tok_a[i] = i + 100
    xor     ecx, ecx
    lea     r8, [rel tok_a]
.fa:
    cmp     ecx, 4096
    jae     .fa_dn
    lea     eax, [ecx + 100]
    mov     [r8 + rcx*4], eax
    inc     ecx
    jmp     .fa
.fa_dn:
    ; Init ctx with default min_shared=1024, timeout=30s
    lea     rdi, [rel ctx]
    xor     esi, esi
    xor     edx, edx
    call    coal_init
    cmp     dword [rel ctx + CCTX_MIN_SHARED], 1024
    jne     .e1
    mov     rax, COAL_TIMEOUT_NS
    cmp     [rel ctx + CCTX_TIMEOUT_NS], rax
    jne     .e2

    ; 1. No active leader -> COAL_BYPASS_NO_ACTIVE (0)
    mov     edi, 2048
    mov     esi, 3000
    call    make_tok_b
    mov     edi, 1
    mov     esi, 1
    mov     edx, 101
    mov     ecx, 3000
    xor     r8d, r8d
    mov     r9, 1000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_NO_ACTIVE
    jne     .e3

    ; Begin leader prefill (4096 tok, start_pos=512, salt=0xABCD)
    lea     rdi, [rel ctx]
    lea     rsi, [rel tok_a]
    mov     edx, 4096
    mov     ecx, 512
    mov     r8, 0xABCD
    call    coal_begin_prefill

    ; 2. Salt mismatch -> COAL_BYPASS_SALT
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_SALT
    jne     .e4

    ; Switch leader to salt=0
    lea     rdi, [rel ctx]
    lea     rsi, [rel tok_a]
    mov     edx, 4096
    mov     ecx, 512
    xor     r8d, r8d
    call    coal_begin_prefill

    ; 3. Multimodal skipped -> COAL_BYPASS_MULTIMODAL
    mov     dword [rel try_p + CTRY_IS_MULTIMODAL], 1
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_MULTIMODAL
    jne     .e5

    ; 4. Short match l=1023 < 1024 -> COAL_BYPASS_SHORT
    mov     edi, 1023
    mov     esi, 2048
    call    make_tok_b
    mov     edi, 1
    mov     esi, 1
    mov     edx, 102
    mov     ecx, 2048
    xor     r8d, r8d
    mov     r9, 1000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_SHORT
    jne     .e6

    ; 5. Identical prompt b_len=1024 clamps l to 1023 < 1024 -> COAL_BYPASS_SHORT
    mov     edi, 1024
    mov     esi, 1024
    call    make_tok_b
    mov     edi, 1
    mov     esi, 1
    mov     edx, 103
    mov     ecx, 1024
    xor     r8d, r8d
    mov     r9, 1000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_SHORT
    jne     .e7

    ; 6. Already cached >= l (have=2048, l=2048) -> COAL_BYPASS_CACHED
    mov     edi, 2048
    mov     esi, 3000
    call    make_tok_b
    mov     edi, 1
    mov     esi, 1
    mov     edx, 104
    mov     ecx, 3000
    mov     r8d, 2048
    mov     r9, 1000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_CACHED
    jne     .e8

    ; 7. Advance leader to 1500; follower l=1200 < 1500 -> COAL_BYPASS_PASSED
    lea     rdi, [rel ctx]
    mov     esi, 1500
    call    coal_advance_prefill
    mov     edi, 1200
    mov     esi, 3000
    call    make_tok_b
    mov     edi, 1
    mov     esi, 1
    mov     edx, 105
    mov     ecx, 3000
    xor     r8d, r8d
    mov     r9, 1000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_PASSED
    jne     .e9

    ; 8. Follower at exact leader_pos=1500 -> HELD! Also add 3000, duplicate 2048, and identical 2048 (clamped 2047)
    mov     edi, 3000
    mov     esi, 3500
    call    make_tok_b
    mov     edi, 2
    mov     esi, 1
    mov     edx, 201
    mov     ecx, 3500
    xor     r8d, r8d
    mov     r9, 1000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e10

    mov     edi, 2048
    mov     esi, 3000
    call    make_tok_b
    mov     edi, 3
    mov     esi, 1
    mov     edx, 202
    mov     ecx, 3000
    mov     r8d, 2047                       ; strictly less than 2048 -> HELD!
    mov     r9, 2000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e11

    ; Duplicate target 2048 -> must NOT duplicate checkpoint in CCTX_CKPTS!
    mov     edi, 4
    mov     esi, 1
    mov     edx, 203
    mov     ecx, 3000
    xor     r8d, r8d
    mov     r9, 3000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e12

    ; Identical 2048 -> clamped target_l == 2047
    mov     edi, 2048
    mov     esi, 2048
    call    make_tok_b
    mov     edi, 5
    mov     esi, 1
    mov     edx, 204
    mov     ecx, 2048
    xor     r8d, r8d
    mov     r9, 4000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e13
    cmp     dword [rel try_p + CTRY_OUT_TARGET_L], 2047
    jne     .e14

    ; Exact pos == leader_pos (1500) -> HELD!
    mov     edi, 1500
    mov     esi, 2000
    call    make_tok_b
    mov     edi, 6
    mov     esi, 1
    mov     edx, 205
    mov     ecx, 2000
    xor     r8d, r8d
    mov     r9, 5000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e15

    ; Verify sorted deduplicated checkpoint plan: [1500, 2047, 2048, 3000] (count=4, holds=5)
    cmp     dword [rel ctx + CCTX_HOLD_COUNT], 5
    jne     .e16
    cmp     dword [rel ctx + CCTX_CKPT_COUNT], 4
    jne     .e17
    cmp     dword [rel ctx + CCTX_CKPTS + 0], 1500
    jne     .e18
    cmp     dword [rel ctx + CCTX_CKPTS + 4], 2047
    jne     .e18
    cmp     dword [rel ctx + CCTX_CKPTS + 8], 2048
    jne     .e18
    cmp     dword [rel ctx + CCTX_CKPTS + 12], 3000
    jne     .e18

    ; coal_next_ckpt(1500) == 1500, coal_next_ckpt(1501) == 2047
    lea     rdi, [rel ctx]
    mov     esi, 1500
    call    coal_next_ckpt
    cmp     eax, 1500
    jne     .e19
    lea     rdi, [rel ctx]
    mov     esi, 1501
    call    coal_next_ckpt
    cmp     eax, 2047
    jne     .e19

    ; 9. Save checkpoint at 2048 -> wakes conn 6 (1500), 5 (2047), 3 (2048), 4 (2048) = 4 woken!
    ;    Leaves conn 2 (3000) held, prunes ckpts to [3000].
    lea     rdi, [rel ctx]
    mov     esi, 2048
    call    coal_on_ckpt_saved
    cmp     eax, 4
    jne     .e20
    cmp     dword [rel ctx + CCTX_HOLD_COUNT], 1
    jne     .e21
    cmp     dword [rel ctx + CCTX_CKPT_COUNT], 1
    jne     .e22
    cmp     dword [rel ctx + CCTX_CKPTS + 0], 3000
    jne     .e22

    ; Pop all 4 ready items and verify payload round-trip + wake_reason == COAL_WAKE_CKPT (1)
    xor     ebx, ebx
.pop4:
    lea     rdi, [rel ctx]
    lea     rsi, [rel pay_out]
    lea     rdx, [rel meta_out]
    call    coal_pop_ready
    cmp     eax, 1
    jne     .e23
    cmp     dword [rel meta_out + 12], COAL_WAKE_CKPT
    jne     .e24
    mov     eax, [rel meta_out + 8]         ; req_id
    or      eax, 0x5A000000
    cmp     [rel pay_out], eax
    jne     .e25
    cmp     [rel pay_out + 156], eax
    jne     .e25
    inc     ebx
    cmp     ebx, 4
    jb      .pop4
    lea     rdi, [rel ctx]
    xor     esi, esi
    xor     edx, edx
    call    coal_pop_ready
    test    eax, eax
    jnz     .e26

    ; 10. Anti-rehold ring blocks re-holding conn=3, gen=1, req=202!
    mov     edi, 3000
    mov     esi, 3500
    call    make_tok_b
    mov     edi, 3
    mov     esi, 1
    mov     edx, 202
    mov     ecx, 3500
    xor     r8d, r8d
    mov     r9, 6000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_UNHELD
    jne     .e27

    ; Keep-alive reused conn=3 with bumped gen=2, req=299 IS allowed!
    mov     edi, 3
    mov     esi, 2
    mov     edx, 299
    mov     ecx, 3500
    xor     r8d, r8d
    mov     r9, 6000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e28

    ; 11. Client disconnect via poll callback: disconnect conn=3 (gen=2)
    ;     Add unique target 3600 on conn=7 and disconnect conn=7 too -> verify orphan 3600 pruned!
    mov     edi, 3600
    mov     esi, 3900
    call    make_tok_b
    mov     edi, 7
    mov     esi, 1
    mov     edx, 300
    mov     ecx, 3900
    xor     r8d, r8d
    mov     r9, 7000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e29
    cmp     dword [rel ctx + CCTX_CKPT_COUNT], 2
    jne     .e29

    mov     qword [rel disc_mask], (1 << 3) | (1 << 7)
    ; Non-monotonic clock (now=500 < start=1000) must NOT timeout conn=2!
    lea     rdi, [rel ctx]
    mov     rsi, 500
    lea     rdx, [rel is_active_cb]
    xor     ecx, ecx
    call    coal_poll_holds
    cmp     eax, 2                          ; conn 3 & 7 dropped
    jne     .e30
    cmp     dword [rel ctx + CCTX_HOLD_COUNT], 1
    jne     .e31
    cmp     dword [rel ctx + CCTX_CKPT_COUNT], 1
    jne     .e31                            ; orphan 3600 pruned!
    cmp     qword [rel ctx + CCTX_STAT_DROPPED_DISC], 2
    jne     .e31
    ; Ready queue must still be empty (disconnected clients NOT pushed!)
    lea     rdi, [rel ctx]
    xor     esi, esi
    xor     edx, edx
    call    coal_pop_ready
    test    eax, eax
    jnz     .e32

    ; 12. Timeout boundary on conn=2 (start_ns = 1000, timeout = 30_000_000_000)
    mov     qword [rel disc_mask], 0
    lea     rdi, [rel ctx]
    mov     rsi, 30000000999                ; 1 ns before timeout
    lea     rdx, [rel is_active_cb]
    xor     ecx, ecx
    call    coal_poll_holds
    test    eax, eax
    jnz     .e33
    lea     rdi, [rel ctx]
    mov     rsi, 30000001000                ; exact timeout
    lea     rdx, [rel is_active_cb]
    xor     ecx, ecx
    call    coal_poll_holds
    cmp     eax, 1
    jne     .e34
    cmp     dword [rel ctx + CCTX_HOLD_COUNT], 0
    jne     .e34
    cmp     dword [rel ctx + CCTX_CKPT_COUNT], 0
    jne     .e34
    lea     rdi, [rel ctx]
    xor     esi, esi
    lea     rdx, [rel meta_out]
    call    coal_pop_ready
    cmp     eax, 1
    jne     .e35
    cmp     dword [rel meta_out + 12], COAL_WAKE_TIMEOUT
    jne     .e35
    ; Timed-out conn=2 (gen=1, req=201) must now be in anti-rehold ring!
    lea     rdi, [rel ctx]
    mov     esi, 2
    mov     edx, 1
    mov     ecx, 201
    call    coal_unheld_contains
    cmp     eax, 1
    jne     .e36

    ; 13. Full queue test: fill all 16 hold slots, 17th returns COAL_BYPASS_FULL (-6)
    xor     ebx, ebx
.fill16:
    cmp     ebx, 16
    jae     .chk17
    mov     edi, ebx
    shl     edi, 6
    add     edi, 1600
    mov     esi, 3900
    call    make_tok_b
    lea     edi, [ebx + 10]
    mov     esi, 1
    lea     edx, [ebx + 500]
    mov     ecx, 3900
    xor     r8d, r8d
    mov     r9, 9000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e37
    inc     ebx
    jmp     .fill16

.chk17:
    cmp     dword [rel ctx + CCTX_HOLD_COUNT], 16
    jne     .e38
    cmp     dword [rel ctx + CCTX_CKPT_COUNT], 16
    jne     .e38
    mov     edi, 2000
    mov     esi, 3900
    call    make_tok_b
    mov     edi, 40
    mov     esi, 1
    mov     edx, 600
    mov     ecx, 3900
    xor     r8d, r8d
    mov     r9, 9000
    call    set_try
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_BYPASS_FULL
    jne     .e39

    ; Explicit cancel of conn=15 frees 1 slot + prunes its checkpoint -> 17th can now be held!
    lea     rdi, [rel ctx]
    mov     esi, 15
    mov     edx, 1
    call    coal_cancel_conn
    cmp     eax, 1
    jne     .e40
    cmp     dword [rel ctx + CCTX_HOLD_COUNT], 15
    jne     .e40
    lea     rdi, [rel ctx]
    lea     rsi, [rel try_p]
    call    coal_try_hold
    cmp     eax, COAL_HELD
    jne     .e41

    ; 14. coal_end_prefill releases all 16 held requests with COAL_WAKE_PREFILL_END (3)
    lea     rdi, [rel ctx]
    call    coal_end_prefill
    cmp     eax, 16
    jne     .e42
    cmp     dword [rel ctx + CCTX_ACTIVE], 0
    jne     .e43
    cmp     dword [rel ctx + CCTX_HOLD_COUNT], 0
    jne     .e43
    cmp     dword [rel ctx + CCTX_CKPT_COUNT], 0
    jne     .e43
    xor     ebx, ebx
.pop16:
    lea     rdi, [rel ctx]
    xor     esi, esi
    lea     rdx, [rel meta_out]
    call    coal_pop_ready
    cmp     eax, 1
    jne     .e44
    cmp     dword [rel meta_out + 12], COAL_WAKE_PREFILL_END
    jne     .e44
    inc     ebx
    cmp     ebx, 16
    jb      .pop16

    ; 15. Anti-rehold ring wraparound (> 32 entries evicts oldest cleanly)
    xor     ebx, ebx
.wrap:
    cmp     ebx, 40
    jae     .wrap_chk
    lea     rdi, [rel ctx]
    mov     esi, 50
    mov     edx, 1
    lea     ecx, [ebx + 1000]
    call    coal_unheld_add
    inc     ebx
    jmp     .wrap
.wrap_chk:
    ; Entry 1000 evicted (40 - 32 = 8), entry 1039 present!
    lea     rdi, [rel ctx]
    mov     esi, 50
    mov     edx, 1
    mov     ecx, 1000
    call    coal_unheld_contains
    test    eax, eax
    jnz     .e45
    lea     rdi, [rel ctx]
    mov     esi, 50
    mov     edx, 1
    mov     ecx, 1039
    call    coal_unheld_contains
    cmp     eax, 1
    jne     .e46

    xor     edi, edi
    jmp     fail_code

.e1:  mov edi, 1
      jmp fail_code
.e2:  mov edi, 2
      jmp fail_code
.e3:  mov edi, 3
      jmp fail_code
.e4:  mov edi, 4
      jmp fail_code
.e5:  mov edi, 5
      jmp fail_code
.e6:  mov edi, 6
      jmp fail_code
.e7:  mov edi, 7
      jmp fail_code
.e8:  mov edi, 8
      jmp fail_code
.e9:  mov edi, 9
      jmp fail_code
.e10: mov edi, 10
      jmp fail_code
.e11: mov edi, 11
      jmp fail_code
.e12: mov edi, 12
      jmp fail_code
.e13: mov edi, 13
      jmp fail_code
.e14: mov edi, 14
      jmp fail_code
.e15: mov edi, 15
      jmp fail_code
.e16: mov edi, 16
      jmp fail_code
.e17: mov edi, 17
      jmp fail_code
.e18: mov edi, 18
      jmp fail_code
.e19: mov edi, 19
      jmp fail_code
.e20: mov edi, 20
      jmp fail_code
.e21: mov edi, 21
      jmp fail_code
.e22: mov edi, 22
      jmp fail_code
.e23: mov edi, 23
      jmp fail_code
.e24: mov edi, 24
      jmp fail_code
.e25: mov edi, 25
      jmp fail_code
.e26: mov edi, 26
      jmp fail_code
.e27: mov edi, 27
      jmp fail_code
.e28: mov edi, 28
      jmp fail_code
.e29: mov edi, 29
      jmp fail_code
.e30: mov edi, 30
      jmp fail_code
.e31: mov edi, 31
      jmp fail_code
.e32: mov edi, 32
      jmp fail_code
.e33: mov edi, 33
      jmp fail_code
.e34: mov edi, 34
      jmp fail_code
.e35: mov edi, 35
      jmp fail_code
.e36: mov edi, 36
      jmp fail_code
.e37: mov edi, 37
      jmp fail_code
.e38: mov edi, 38
      jmp fail_code
.e39: mov edi, 39
      jmp fail_code
.e40: mov edi, 40
      jmp fail_code
.e41: mov edi, 41
      jmp fail_code
.e42: mov edi, 42
      jmp fail_code
.e43: mov edi, 43
      jmp fail_code
.e44: mov edi, 44
      jmp fail_code
.e45: mov edi, 45
      jmp fail_code
.e46: mov edi, 46
      jmp fail_code
"""
        with tempfile.TemporaryDirectory() as td:
            res = _build_and_run_nasm(Path(td), "t_coalesce", asm_src)
            self.assertEqual(res.returncode, 0, f"failed at step {res.returncode}: {res.stderr}")

    def test_pfx_peek_longest_len_readonly_and_coalesce_flag(self):
        asm_src = r"""
bits 64
default rel
%include "prefix_cache_x86.inc"
global _start

section .bss
alignb 64
g_cfg:      resb PFX_CFG_SIZE
g_ctx:      resb PFX_CTX_SIZE
g_toks:     resd 256
g_other:    resd 256
g_arena:    resb (2 << 20)

section .text
fail:
    mov     eax, 60
    syscall

_start:
    xor     ecx, ecx
    lea     r8, [rel g_toks]
    lea     r9, [rel g_other]
.ft:
    cmp     ecx, 256
    jae     .ft_dn
    lea     eax, [ecx + 1]
    mov     [r8 + rcx*4], eax
    lea     eax, [ecx + 9000]
    mov     [r9 + rcx*4], eax
    inc     ecx
    jmp     .ft
.ft_dn:
    cld
    lea     rdi, [rel g_cfg]
    xor     eax, eax
    mov     ecx, PFX_CFG_SIZE / 8
    rep     stosq
    mov     qword [rel g_cfg + PFX_CFG_RAM_BUDGET], (2 << 20)
    lea     rax, [rel g_arena]
    mov     [rel g_cfg + PFX_CFG_ARENA_PTR], rax
    mov     qword [rel g_cfg + PFX_CFG_GDN_BYTES], 256
    mov     dword [rel g_cfg + PFX_CFG_KV_BLK_BYTES], 256
    mov     dword [rel g_cfg + PFX_CFG_BLK_TOKS], 64
    mov     dword [rel g_cfg + PFX_CFG_MAX_SLOTS], 8
    mov     dword [rel g_cfg + PFX_CFG_MAX_KV_BLKS], 64
    mov     dword [rel g_cfg + PFX_CFG_MAX_BLKS_SLOT], 8
    mov     dword [rel g_cfg + PFX_CFG_MAX_TOKS_SLOT], 256
    mov     dword [rel g_cfg + PFX_CFG_N_RANKS], 1
    mov     dword [rel g_cfg + PFX_CFG_FLAGS], PFX_CFGF_NO_HUGETLB

    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_cfg]
    xor     edx, edx
    call    pfx_init
    test    eax, eax
    js      .e1

    ; Insert slot 0 at len=64 with PFX_SLF_COALESCE
    sub     rsp, 8
    push    qword PFX_SLF_COALESCE
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 64
    mov     ecx, 1
    xor     r8d, r8d
    mov     r9d, PFX_INVALID_ID
    call    pfx_insert_checkpoint_cow
    add     rsp, 16
    test    eax, eax
    js      .e2
    mov     r12d, eax

    ; Insert slot 1 (COW child) at len=128 with PFX_SLF_COALESCE
    sub     rsp, 8
    push    qword PFX_SLF_COALESCE
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 128
    mov     ecx, 2
    xor     r8d, r8d
    mov     r9d, r12d
    call    pfx_insert_checkpoint_cow
    add     rsp, 16
    test    eax, eax
    js      .e3
    mov     r13d, eax

    ; Record LRU head/tail before peek
    mov     r14d, [rel g_ctx + PFX_CTX_LRU_HEAD]
    mov     r15d, [rel g_ctx + PFX_CTX_LRU_TAIL]

    ; Peek at len=100 -> must return 64
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 100
    call    pfx_peek_longest_len
    cmp     eax, 64
    jne     .e4

    ; Peek at len=200 -> must return 128
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 200
    call    pfx_peek_longest_len
    cmp     eax, 128
    jne     .e5

    ; Peek non-matching -> must return 0
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_other]
    mov     edx, 200
    call    pfx_peek_longest_len
    test    eax, eax
    jnz     .e6

    ; Verify ZERO mutation to HITS, MISSES, LRU head/tail, and slot 0 hit_count!
    cmp     qword [rel g_ctx + PFX_CTX_HITS], 0
    jne     .e7
    cmp     qword [rel g_ctx + PFX_CTX_MISSES], 0
    jne     .e8
    cmp     [rel g_ctx + PFX_CTX_LRU_HEAD], r14d
    jne     .e9
    cmp     [rel g_ctx + PFX_CTX_LRU_TAIL], r15d
    jne     .e10
    lea     rdi, [rel g_ctx]
    mov     esi, r12d
    call    _pfx_slot_ptr
    cmp     dword [rax + PFX_SL_HIT_COUNT], 0
    jne     .e11
    test    dword [rax + PFX_SL_FLAGS], PFX_SLF_COALESCE
    jz      .e12

    ; Namespace salt isolation on peek
    lea     rdi, [rel g_ctx]
    mov     rsi, 0x123456789ABCDEF0
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_ctx]
    lea     rsi, [rel g_toks]
    mov     edx, 200
    call    pfx_peek_longest_len
    test    eax, eax
    jnz     .e13

    xor     edi, edi
    jmp     fail
.e1:  mov edi, 1
      jmp fail
.e2:  mov edi, 2
      jmp fail
.e3:  mov edi, 3
      jmp fail
.e4:  mov edi, 4
      jmp fail
.e5:  mov edi, 5
      jmp fail
.e6:  mov edi, 6
      jmp fail
.e7:  mov edi, 7
      jmp fail
.e8:  mov edi, 8
      jmp fail
.e9:  mov edi, 9
      jmp fail
.e10: mov edi, 10
      jmp fail
.e11: mov edi, 11
      jmp fail
.e12: mov edi, 12
      jmp fail
.e13: mov edi, 13
      jmp fail
"""
        with tempfile.TemporaryDirectory() as td:
            res = _build_and_run_nasm(Path(td), "t_pfx_peek", asm_src)
            self.assertEqual(res.returncode, 0, f"failed at step {res.returncode}: {res.stderr}")

    def test_serve_runtime_readonly_image_detector(self):
        # Verify srv_body_has_image_url matches real messages[].content[].image_url without
        # false-matching tools/extra_body and without mutating g_vis_n_images!
        fp_body = json.dumps(
            {
                "model": "q",
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"image_url": "x"}}}],
                "extra_body": {"image_url": "y"},
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "image_url": "ignored"}]}],
            }
        ).encode("utf-8")
        mm_body = json.dumps(
            {
                "model": "q",
                "messages": [
                    {"role": "user", "content": "plain"},
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///tmp/a.ppm"}}]},
                ],
            }
        ).encode("utf-8")
        txt_body = json.dumps({"model": "q", "messages": [{"role": "user", "content": "hello"}]}).encode("utf-8")
        asm_src = (
            "bits 64\ndefault rel\n"
            '%include "constants.inc"\n'
            '%include "http_openai.inc"\n'
            '%include "serving_safety.inc"\n'
            '%include "serve_runtime.inc"\n'
            "global _start\n"
            "section .rodata\nalign 8\nd_1e6: dq 1000000.0\n"
            + _db_bytes("b_fp", fp_body)
            + _db_bytes("b_mm", mm_body)
            + _db_bytes("b_txt", txt_body)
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
g_vis_rope_delta: resd 1
g_tp1_mode: resd 1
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

section .text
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
pr7_rng_seed:
pr7_presence_reset:
pr7_presence_mark:
q38_pr4_shutdown:
q38_vision_clear_request:
q38_vision_get_hash_salt:
_vis_mmap_ro:
q38_vision_prepare_images:
q38_vision_encode_all:
q38_vision_setup_mrope:
encode_multimodal_prompt:
gg_encode_prompt:
q38_engine_reset:
q38_loop_reset_seq:
q38_loop_reset_seq_empty:
q38_loop_feed_tokens:
q38_loop_clip_prefill_chunk:
q38_loop_ensure_compiled_t:
q38_loop_on_token:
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
sys_mmap_anon:
sys_munmap:
str_len:
    xor     eax, eax
    ret

_start:
    mov     dword [rel g_vis_n_images], 77  ; sentinel must stay untouched!
    lea     rdi, [rel b_fp]
    mov     esi, b_fp_len
    call    srv_body_has_image_url
    test    eax, eax
    jnz     .f1
    lea     rdi, [rel b_txt]
    mov     esi, b_txt_len
    call    srv_body_has_image_url
    test    eax, eax
    jnz     .f2
    lea     rdi, [rel b_mm]
    mov     esi, b_mm_len
    call    srv_body_has_image_url
    cmp     eax, 1
    jne     .f3
    cmp     dword [rel g_vis_n_images], 77
    jne     .f4
    mov     eax, 60
    xor     edi, edi
    syscall
.f1: mov edi, 1
     jmp .ex
.f2: mov edi, 2
     jmp .ex
.f3: mov edi, 3
     jmp .ex
.f4: mov edi, 4
.ex: mov eax, 60
     syscall
"""
        )
        with tempfile.TemporaryDirectory() as td:
            res = _build_and_run_nasm(Path(td), "t_mm_det", asm_src)
            self.assertEqual(res.returncode, 0, f"failed at step {res.returncode}: {res.stderr}")

    def test_serve_runtime_e2e_evict_only_400_and_coalescing(self):
        # End-to-end live loopback TCP test linking REAL http_openai.inc + serving_safety.inc
        # + serve_runtime.inc with mocked GPU/tokenizer callbacks to verify:
        #   1. --pc-evict-only: 0 release dumps, 0 ms in-place GPU extension hit,
        #      eviction dump strictly when diverging & held >= pc_min_tokens.
        #   2. Over-budget prompt (> g_max_seq) returns HTTP 400 typed context_over_budget JSON
        #      and leaves resident idle GPU slot intact.
        #   3. Simultaneous 2-request burst triggers real srv_coal_poll_and_drain hold, exact
        #      chunk clipping at divergence l=2048, PFX_SLF_COALESCE checkpoint emit, wake into
        #      ready_q, and follower adoption of 2048 cached_tokens (prefilling only 952 tok).
        asm_src = r"""
bits 64
default rel
%include "constants.inc"
%include "http_openai.inc"
%include "serving_safety.inc"
%include "serve_runtime.inc"
global _start

section .rodata
align 8
d_1e6:      dq 1000000.0
s_model:    db "voltasm-e2e", 0
s_tok_ok:   db "OK", 0

section .bss
alignb 64
g_ctx:                  resb 4096
g_max_seq:              resd 1
g_kv_q8:                resd 1
g_kv_fp16_valid_end:    resd 1
g_vis_last_ns:          resq 1
cfg_df2_path:           resq 1
prompt_buf:             resd 262144
one_tok:                resd 4
df2_vids:               resd 16
df2_ttoks:              resd 16
g_df2_last_verify_b:    resd 1
g_df2_last_mode:        resd 1
g_df2_last_k:           resd 1
g_df2_last_draft_ns:    resq 1
g_df2_last_verify_ns:   resq 1
gg_im_end:              resd 1
gg_tok_think_open:      resd 1
gg_tok_think_close:     resd 1
gg_tok_tool_open:       resd 1
gg_tok_tool_close:      resd 1
g_serve_mode:           resd 1
g_pfx_budget_mib:       resd 1
g_pfx_active:           resd 1
g_pfx_last_restore_ns:  resq 1
g_pfx_last_save_ns:     resq 1
g_pfx_last_cached_toks: resd 1
g_pfx_last_slot_id:     resd 1
g_vis_inited:           resd 1
g_vis_mem_ptrs:         resq 64
g_vis_mem_lens:         resq 64
g_vis_img_paths:        resq 64
g_vis_n_images:         resd 1
g_vis_rope_delta:       resd 1
g_tp1_mode:             resd 1
g_loop_active:          resd 1
g_loop_req_t_override:  resd 1
g_loop_cd_mode:         resd 1
g_pfx_last_df2_restored: resd 1
g_df2_ring_synced:      resd 1
g_df2_last_prob_n_comm: resd 1
g_sampling_active:      resd 1
g_sampler_cfg:          resb 32
g_req_rng:              resb 16
g_presence_bitset:      resb 31040
g_kv_fp4_nope:          resd 1
g_gpu_poisoned:         resd 1
g_pc_evict_only:        resd 1
g_pc_min_tokens:        resd 1

; Mock telemetry & 8-slot in-memory URC checkpoint store (4096 tok/slot)
alignb 16
m_save_cnt:             resd 1
m_restore_cnt:          resd 1
m_reset_cnt:            resd 1
m_fwd_toks:             resd 1
m_save_lens:            resd 16
m_save_flags:           resd 16
m_save_async:           resd 16
m_ck_cnt:               resd 1
m_ck_lens:              resd 8
m_ck_toks:              resd (8 * 4096)
m_pbuf:                 resb 16
m_stats_out:            resq 16

section .text
sys_write_str:
sys_print_u64:
parse_u64:
write_f64_2dp:
q38_pfx_async_fence:
q38_async_kv_poll_hook:
pr7_rng_seed:
pr7_presence_reset:
pr7_presence_mark:
q38_pr4_shutdown:
q38_vision_clear_request:
q38_vision_get_hash_salt:
_vis_mmap_ro:
q38_vision_prepare_images:
q38_vision_encode_all:
q38_vision_setup_mrope:
encode_multimodal_prompt:
q38_loop_reset_seq:
q38_loop_reset_seq_empty:
q38_loop_feed_tokens:
q38_loop_ensure_compiled_t:
q38_loop_on_token:
q38_sam_reset:
q38_sam_feed_prompt:
q38_sam_step_anchor:
q38_sam_on_step_done:
q38_sam_record_commit:
q38_df2_ingest_tap_slice:
q38_df2_begin_decode:
q38_df2_step:
q38_df2_commit_meta:
q38_df2_flush:
sys_mmap_anon:
sys_munmap:
    xor     eax, eax
    ret

q38_loop_clip_prefill_chunk:
    mov     eax, esi
    ret

q38_engine_reset:
    inc     dword [rel m_reset_cnt]
    xor     eax, eax
    ret

q38_forward_batch:
    ; (rdi=toks, esi=B, edx=start_pos) -> eax = 42
    add     [rel m_fwd_toks], esi
    mov     eax, 42
    ret

tok_decode_to_buf:
    ; (edi=tok, rsi=dst, edx=cap) -> rax = 2 ("OK")
    cmp     edx, 2
    jb      .td0
    mov     word [rsi], 0x4B4F
    mov     eax, 2
    ret
.td0:
    xor     eax, eax
    ret

str_len:
    xor     eax, eax
.sl:
    cmp     byte [rdi + rax], 0
    je      .sd
    inc     rax
    jmp     .sl
.sd:
    ret

sys_clock_ns:
    sub     rsp, 24
    mov     eax, 228                        ; SYS_clock_gettime
    mov     edi, 1                          ; CLOCK_MONOTONIC
    mov     rsi, rsp
    syscall
    mov     rax, [rsp]
    imul    rax, rax, 1000000000
    add     rax, [rsp + 8]
    add     rsp, 24
    ret

; Parse unsigned int advancing rdi; skip optional ','
_m_pu32:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .dn
    imul    eax, eax, 10
    add     eax, ecx
    inc     rdi
    jmp     .lp
.dn:
    cmp     byte [rdi], ','
    jne     .rt
    inc     rdi
.rt:
    ret

; Mock gg_encode_prompt(rdi=str "LEN,DIV,TAG", rsi=out, edx=cap) -> rax=LEN (or -1 if > cap)
gg_encode_prompt:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13d, edx
    call    _m_pu32
    mov     ebx, eax                        ; LEN
    call    _m_pu32
    mov     r8d, eax                        ; DIV
    call    _m_pu32
    mov     r9d, eax                        ; TAG
    cmp     ebx, r13d
    ja      .full
    imul    r9d, r9d, 100000
    xor     ecx, ecx
.fill:
    cmp     ecx, ebx
    jae     .ok
    lea     eax, [ecx + 1000]
    cmp     ecx, r8d
    jb      .st
    lea     eax, [r9d + ecx]
.st:
    mov     [r12 + rcx*4], eax
    inc     ecx
    jmp     .fill
.ok:
    mov     eax, ebx
    jmp     .ret
.full:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal mock lookup helper: (rdi=toks, esi=n_toks) -> eax = best_len (<= n_toks-1), edx = slot_id
_m_find_best:
    push    rbx
    push    r12
    push    r13
    xor     r12d, r12d                      ; best_len
    mov     r13d, PFX_INVALID_ID            ; best_slot
    cmp     esi, 2
    jb      .done
    lea     r10d, [esi - 1]                 ; max_len
    xor     ebx, ebx
.lp:
    cmp     ebx, [rel m_ck_cnt]
    jae     .done
    lea     rcx, [rel m_ck_lens]
    mov     r8d, [rcx + rbx*4]
    cmp     r8d, r10d
    ja      .nx
    cmp     r8d, r12d
    jbe     .nx
    mov     rax, rbx
    shl     rax, 14                         ; * 4096 * 4
    lea     r9, [rel m_ck_toks]
    add     r9, rax
    xor     ecx, ecx
.eq:
    cmp     ecx, r8d
    jae     .hit
    mov     eax, [rdi + rcx*4]
    cmp     eax, [r9 + rcx*4]
    jne     .nx
    inc     ecx
    jmp     .eq
.hit:
    mov     r12d, r8d
    mov     r13d, ebx
.nx:
    inc     ebx
    jmp     .lp
.done:
    mov     eax, r12d
    mov     edx, r13d
    pop     r13
    pop     r12
    pop     rbx
    ret

q38_pfx_peek_longest:
    call    _m_find_best
    ret

q38_pfx_lookup_and_restore:
    inc     dword [rel m_restore_cnt]
    call    _m_find_best
    mov     [rel g_pfx_last_cached_toks], eax
    mov     [rel g_pfx_last_slot_id], edx
    ret

q38_pfx_save_checkpoint_async:
    mov     r9d, 1
    jmp     _m_save_common
q38_pfx_save_checkpoint:
    xor     r9d, r9d
_m_save_common:
    ; (rdi=toks, esi=n_toks, rdx=salt, ecx=parent, r8d=flags, r9d=is_async)
    push    rbx
    mov     ebx, [rel m_save_cnt]
    cmp     ebx, 16
    jae     .cp_ck
    lea     rax, [rel m_save_lens]
    mov     [rax + rbx*4], esi
    lea     rax, [rel m_save_flags]
    mov     [rax + rbx*4], r8d
    lea     rax, [rel m_save_async]
    mov     [rax + rbx*4], r9d
.cp_ck:
    inc     dword [rel m_save_cnt]
    mov     ebx, [rel m_ck_cnt]
    cmp     ebx, 8
    jae     .full
    cmp     esi, 4096
    ja      .full
    lea     rax, [rel m_ck_lens]
    mov     [rax + rbx*4], esi
    mov     rax, rbx
    shl     rax, 14
    push    rdi
    mov     rcx, rsi
    mov     rsi, rdi
    lea     rdi, [rel m_ck_toks]
    add     rdi, rax
    cld
    rep     movsd
    pop     rdi
    inc     dword [rel m_ck_cnt]
    mov     eax, ebx
    pop     rbx
    ret
.full:
    mov     eax, -1
    pop     rbx
    ret

wait_pop_req:
.lp:
    lea     rdi, [rel g_coal_ctx]
    lea     rsi, [rel g_http_req]
    xor     edx, edx
    call    coal_pop_ready
    cmp     eax, 1
    je      .got
    lea     rdi, [rel g_http_srv]
    mov     esi, 20
    call    http_server_poll_once
    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_req]
    call    http_server_pop_request
    cmp     eax, 1
    jne     .lp
.got:
    ret

_start:
    ; Init globals
    mov     dword [rel g_max_seq], 4096
    mov     dword [rel g_pfx_active], 1
    mov     dword [rel g_pfx_budget_mib], 8192
    mov     dword [rel g_pc_evict_only], 1
    mov     dword [rel g_pc_min_tokens], 1024
    mov     dword [rel srv_tok_im_end], 248046
    mov     dword [rel srv_tok_tool_open], 248058
    mov     dword [rel srv_tok_tool_close], 248059
    mov     qword [rel g_ctx + CTX_EOS_1], 248044
    mov     qword [rel g_ctx + CTX_EOS_2], 248046

    cld
    lea     rdi, [rel g_http_cfg]
    xor     eax, eax
    mov     ecx, HCFG_SIZE / 8
    rep     stosq
    mov     dword [rel g_http_cfg + HCFG_BIND_IPV4_BE], HTTP_LOOPBACK_BE
    mov     word  [rel g_http_cfg + HCFG_PORT], 0
    mov     word  [rel g_http_cfg + HCFG_MAX_CONNS], 16
    mov     qword [rel g_http_cfg + HCFG_MAX_BODY_BYTES], 65536
    mov     dword [rel g_http_cfg + HCFG_HDR_TIMEOUT_MS], 5000
    mov     dword [rel g_http_cfg + HCFG_BODY_TIMEOUT_MS], 5000
    lea     rax, [rel s_model]
    mov     [rel g_http_cfg + HCFG_MODEL_ID_PTR], rax
    mov     dword [rel g_http_cfg + HCFG_MODEL_ID_LEN], 11
    lea     rax, [rel tok_decode_to_buf]
    mov     [rel g_http_cfg + HCFG_ON_DETOKENIZE], rax

    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_cfg]
    call    http_server_init
    test    eax, eax
    js      .err

    lea     rdi, [rel g_coal_ctx]
    mov     esi, COAL_MIN_SHARED
    mov     rdx, COAL_TIMEOUT_NS
    call    coal_init

    ; Emit ephemeral port ASCII + '\n'
    movzx   eax, word [rel g_http_srv + HSRV_BOUND_PORT]
    lea     rdi, [rel m_pbuf + 15]
    mov     byte [rdi], 10
    mov     ecx, 10
.pd:
    dec     rdi
    xor     edx, edx
    div     ecx
    add     dl, '0'
    mov     [rdi], dl
    test    eax, eax
    jnz     .pd
    lea     rdx, [rel m_pbuf + 16]
    sub     rdx, rdi
    mov     rsi, rdi
    mov     eax, 1
    mov     edi, 1
    syscall

    ; Serve 6 sequential requests (Turn1, 400-over, Turn2-ext, Turn3-div, Turn4-short, Turn5-div)
    xor     r12d, r12d
.seq:
    cmp     r12d, 6
    jae     .wait_burst
    call    wait_pop_req
    call    serve_handle_one_request
    inc     r12d
    jmp     .seq

.wait_burst:
    ; Wait until BOTH burst requests (A and B) are queued in HTTP request ring
    lea     rdi, [rel g_http_srv]
    mov     esi, 20
    call    http_server_poll_once
    mov     eax, [rel g_http_srv + HSRV_REQ_HEAD]
    sub     eax, [rel g_http_srv + HSRV_REQ_TAIL]
    cmp     eax, 2
    jb      .wait_burst

    ; Pop & handle leader A (drains & holds B, emits coalesce ckpt at 2048, wakes B into ready_q!)
    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_req]
    call    http_server_pop_request
    call    serve_handle_one_request

    ; Pop follower B strictly from coal_pop_ready!
    lea     rdi, [rel g_coal_ctx]
    lea     rsi, [rel g_http_req]
    xor     edx, edx
    call    coal_pop_ready
    cmp     eax, 1
    jne     .err
    call    serve_handle_one_request

    ; Flush final TX frames
    lea     rdi, [rel g_http_srv]
    mov     esi, 30
    call    http_server_poll_once

    ; Write binary telemetry summary to stdout (12 x u64 = 96 B)
    lea     r12, [rel m_stats_out]
    mov     eax, [rel m_save_cnt]
    mov     [r12 + 0], rax
    mov     eax, [rel m_restore_cnt]
    mov     [r12 + 8], rax
    mov     eax, [rel m_reset_cnt]
    mov     [r12 + 16], rax
    mov     eax, [rel m_fwd_toks]
    mov     [r12 + 24], rax
    mov     rax, [rel g_coal_ctx + CCTX_STAT_HELD]
    mov     [r12 + 32], rax
    mov     rax, [rel g_coal_ctx + CCTX_STAT_WOKEN_CKPT]
    mov     [r12 + 40], rax
    mov     rax, [rel g_coal_ctx + CCTX_STAT_CKPTS_SAVED]
    mov     [r12 + 48], rax
    ; Pack first 4 save (len | flags<<32)
    mov     eax, [rel m_save_lens + 0]
    mov     ecx, [rel m_save_flags + 0]
    shl     rcx, 32
    or      rax, rcx
    mov     [r12 + 56], rax
    mov     eax, [rel m_save_lens + 4]
    mov     ecx, [rel m_save_flags + 4]
    shl     rcx, 32
    or      rax, rcx
    mov     [r12 + 64], rax
    mov     eax, [rel m_save_lens + 8]
    mov     ecx, [rel m_save_flags + 8]
    shl     rcx, 32
    or      rax, rcx
    mov     [r12 + 72], rax
    mov     eax, [rel m_save_lens + 12]
    mov     ecx, [rel m_save_flags + 12]
    shl     rcx, 32
    or      rax, rcx
    mov     [r12 + 80], rax
    mov     rax, [rel g_http_srv + HSRV_TOTAL_BAD_REQS]
    mov     [r12 + 88], rax

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, 96
    syscall

    lea     rdi, [rel g_http_srv]
    call    http_server_destroy
    mov     eax, 60
    xor     edi, edi
    syscall
.err:
    mov     eax, 60
    mov     edi, 1
    syscall
"""

        def _post(port: int, prompt: str):
            payload = json.dumps(
                {"model": "voltasm-e2e", "prompt": prompt, "max_tokens": 1, "stream": False}
            ).encode("utf-8")
            req = (
                f"POST /v1/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + payload
            s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            s.sendall(req)
            return s

        def _read_resp(s: socket.socket):
            try:
                chunks = []
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    chunks.append(d)
                raw = b"".join(chunks)
            finally:
                s.close()
            hdr_b, body_b = raw.split(b"\r\n\r\n", 1)
            status = int(hdr_b.split(b" ", 2)[1])
            return status, json.loads(body_b.decode("utf-8"))

        with tempfile.TemporaryDirectory() as td:
            exe = _build_nasm_only(Path(td), "t_e2e_srv", asm_src)
            proc = subprocess.Popen([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                port = int(proc.stdout.readline().decode("ascii").strip())
                # 1. Turn 1: 1200 tok (evict-only -> 0 release dumps)
                st1, b1 = _read_resp(_post(port, "1200,1200,1"))
                self.assertEqual(st1, 200)
                self.assertEqual(b1["usage"]["prompt_tokens"], 1200)
                self.assertEqual(b1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

                # 2. Over-budget: 5000 > 4096 -> typed HTTP 400 (preserves Turn 1 live slot!)
                st_ov, b_ov = _read_resp(_post(port, "5000,0,9"))
                self.assertEqual(st_ov, 400)
                err = b_ov["error"]
                self.assertEqual(err["type"], "context_over_budget")
                self.assertEqual(err["code"], "context_length_exceeded")
                self.assertEqual(err["param"], "prompt")
                self.assertEqual(err["prompt_tokens"], 5000)
                self.assertEqual(err["max_context_tokens"], 4096)
                self.assertEqual(err["excess_tokens"], 904)
                self.assertEqual(err["active_slots"], 1)

                # 3. Turn 2: extends Turn 1 (1200 -> 1300) -> in-place GPU hit (cached=1200!)
                st2, b2 = _read_resp(_post(port, "1300,1200,1"))
                self.assertEqual(st2, 200)
                self.assertEqual(b2["usage"]["prompt_tokens"], 1300)
                self.assertEqual(b2["usage"]["prompt_tokens_details"]["cached_tokens"], 1200)

                # 4. Turn 3: diverges (500 < 1300) -> evicts Turn 2 (dumps 1300 >= 1024)
                st3, b3 = _read_resp(_post(port, "1400,500,2"))
                self.assertEqual(st3, 200)
                self.assertEqual(b3["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

                # 5. Turn 4: short prompt (600 < 1024) -> evicts Turn 3 (dumps 1400 >= 1024)
                st4, _ = _read_resp(_post(port, "600,600,3"))
                self.assertEqual(st4, 200)

                # 6. Turn 5: diverges -> evicts Turn 4 (600 < 1024 -> NO dump!)
                st5, _ = _read_resp(_post(port, "700,100,4"))
                self.assertEqual(st5, 200)

                # 7+8. Concurrent burst: A (3000, div=2048, tag=5) & B (3000, div=2048, tag=6)
                sa = _post(port, "3000,2048,5")
                sb = _post(port, "3000,2048,6")
                sta, ba = _read_resp(sa)
                stb, bb = _read_resp(sb)
                self.assertEqual(sta, 200)
                self.assertEqual(stb, 200)
                self.assertEqual(ba["usage"]["prompt_tokens"], 3000)
                self.assertEqual(ba["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
                self.assertEqual(bb["usage"]["prompt_tokens"], 3000)
                self.assertEqual(bb["usage"]["prompt_tokens_details"]["cached_tokens"], 2048)

                raw_stats = proc.stdout.read(96)
                rc = proc.wait(timeout=5.0)
                self.assertEqual(rc, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

            (
                save_cnt, restore_cnt, reset_cnt, fwd_toks,
                stat_held, stat_woken_ckpt, stat_ckpts_saved,
                s0, s1, s2, s3, bad_reqs,
            ) = struct.unpack("<12Q", raw_stats)
            saves = [(x & 0xFFFFFFFF, x >> 32) for x in (s0, s1, s2, s3)]
            # Saves:
            #   0: Turn 2 (1300, PROMPT_END=8) evicted by Turn 3
            #   1: Turn 3 (1400, PROMPT_END=8) evicted by Turn 4
            #      (Turn 4 len=600 < 1024 skipped; Turn 5 len=700 < 1024 skipped!)
            #   2: Burst leader A mid-prefill coalesce ckpt (2048, PFX_SLF_COALESCE=64)
            #   3: Burst leader A (3000, PROMPT_END=8) evicted when follower B adopts 2048
            self.assertEqual(save_cnt, 4)
            self.assertEqual(saves[0], (1300, 1 << 3))
            self.assertEqual(saves[1], (1400, 1 << 3))
            self.assertEqual(saves[2], (2048, 1 << 6))
            self.assertEqual(saves[3], (3000, 1 << 3))
            # Forward tokens: 1200 + 100 (ext!) + 1400 + 600 + 700 + 3000 + 952 (coalesced!) = 7952
            self.assertEqual(fwd_toks, 1200 + 100 + 1400 + 600 + 700 + 3000 + 952)
            # Restore skipped on Turn 2 (in-place GPU extension!) -> 6 calls (T1, T3, T4, T5, A, B)
            self.assertEqual(restore_cnt, 6)
            # Reset skipped on Turn 2 (in-place!) AND follower B (URC hit 2048!) -> 5 resets
            self.assertEqual(reset_cnt, 5)
            self.assertEqual((stat_held, stat_woken_ckpt, stat_ckpts_saved), (1, 1, 1))
            self.assertEqual(bad_reqs, 1)


if __name__ == "__main__":
    unittest.main()
