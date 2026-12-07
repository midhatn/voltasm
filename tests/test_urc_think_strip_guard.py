"""Focused CPU x86-64 NASM unit tests for:
  1. --pc-evict-only Turn-2 <think>-strip eviction-dump skip guard
     (srv_tok_is_newline, srv_is_evict_think_strip, and .sho_eo_chk_dump in
     engine/qwen38/serve_runtime.inc), covering both stripped / empty-closed
     <think>\\n\\n</think>\\n\\n continuations and BPE-merged leading newlines
     (e.g. "assistant\\n" + "\\n\\n" -> "\\n\\n\\n") plus conservative negative
     controls, System V ABI 16-byte stack alignment, and register preservation.
  2. 16-byte System V ABI stack alignment and return/flag preservation in
     q38_async_kv_poll_hook and q38_pfx_async_fence
     (engine/qwen38/serve_scale_runtime.inc).
"""
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
QWEN38_DIR = REPO_ROOT / "engine" / "qwen38"
SERVE_INC = QWEN38_DIR / "serve_runtime.inc"
SCALE_INC = QWEN38_DIR / "serve_scale_runtime.inc"

TOK_NL = 198            # "\n"
TOK_NL2 = 271           # "\n\n"
TOK_NL3 = 1406          # "\n\n\n" (BPE merge of "assistant\n" + "\n\n")
TOK_NL4 = 1432          # "\n\n\n\n"
TOK_CRLF2 = 1490        # "\r\n\r\n"
TOK_NL_TRUNC = 1491     # 32 bytes of "\n" (triggers conservative truncation reject)
TOK_IM_END = 248046     # "<|im_end|>"
TOK_THINK_OPEN = 248068 # "<think>"
TOK_THINK_CLOSE = 248069 # "</think>"


def _build_and_run_nasm(td: Path, name: str, asm_src: str) -> bytes:
    nasm = shutil.which("nasm")
    ld = shutil.which("ld")
    if not nasm or not ld:
        raise unittest.SkipTest("nasm and ld are required for live x86-64 tests")
    src = td / f"{name}.asm"
    obj = td / f"{name}.o"
    exe = td / name
    src.write_text(asm_src, encoding="utf-8", newline="\n")
    res = subprocess.run(
        [nasm, "-f", "elf64", "-Werror", "-I", f"{QWEN38_DIR}/", str(src), "-o", str(obj)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"nasm failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
    res = subprocess.run(
        [ld, "-static", "-nostdlib", str(obj), "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"ld failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
    run = subprocess.run([str(exe)], capture_output=True, check=False, timeout=15)
    if run.returncode != 0:
        raise AssertionError(
            f"{name} exited with code {run.returncode}; stderr={run.stderr!r}"
        )
    return run.stdout


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux x86-64 static ELF test")
class TestUrcThinkStripGuardAndAbi(unittest.TestCase):
    def test_evict_only_turn2_think_strip_guard(self) -> None:
        raw_srv = SERVE_INC.read_text(encoding="utf-8")
        h_start = raw_srv.index("srv_tok_is_newline:\n")
        h_end = raw_srv.index("serve_handle_one_request:\n", h_start)
        helper_block = raw_srv[h_start:h_end]

        s_idx = raw_srv.index(
            "    cmp     dword [rel g_pc_evict_only], 0\n"
            "    je      .sho_pfx_urc_lookup\n"
        )
        e_idx = raw_srv.index(".sho_pfx_urc_lookup:\n", s_idx)
        eo_block = raw_srv[s_idx:e_idx]

        # Each case: (name, live_tail, prompt_tail, expected_dump, opts)
        # Shared prefix is [100..1299] of length 1200; tails are written starting
        # at index 1200 in srv_live_toks and prompt_buf.
        cases = [
            # --- Positive cases: SKIP redundant blocking evict dump (0) ---
            (
                "stripped_1nl",
                [TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL, 501, 502, 503, 504],
                [501, 502, 503, 504, TOK_IM_END],
                0,
                {},
            ),
            (
                "stripped_2nl",
                [TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL, TOK_NL, 601, 602],
                [601, 602, TOK_IM_END],
                0,
                {},
            ),
            (
                "stripped_0nl",
                [TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, 501, 502, 503, 504],
                [501, 502, 503, 504, TOK_IM_END],
                0,
                {},
            ),
            (
                "stripped_1tok_reply_im_end",
                [TOK_THINK_OPEN, TOK_THINK_CLOSE, TOK_NL, 777],
                [777, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_bpe_merged_nl3",
                [TOK_NL, TOK_THINK_OPEN, TOK_NL, 9001, TOK_THINK_CLOSE, TOK_NL2, 785, 786, 787, 788, 789],
                [TOK_NL3, 785, 786, 787, 788, 789, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_bpe_merged_nl2",
                [TOK_NL, TOK_THINK_OPEN, TOK_NL, 9001, TOK_THINK_CLOSE, TOK_NL, 785, 786, 787, 788],
                [TOK_NL2, 785, 786, 787, 788, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_bpe_merged_nl4",
                [TOK_NL, TOK_THINK_OPEN, TOK_NL, 9001, TOK_THINK_CLOSE, TOK_NL3, 785, 786, 787, 788],
                [TOK_NL4, 785, 786, 787, 788, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_bpe_greedy_nl2_plus_nl1",
                [TOK_NL, TOK_THINK_OPEN, TOK_NL, 9001, TOK_THINK_CLOSE, TOK_NL2, 785, 786, 787, 788],
                [TOK_NL2, TOK_NL, 785, 786, 787, 788, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_unmerged_nl1_plus_nl2",
                [TOK_NL, TOK_THINK_OPEN, TOK_NL, 9001, TOK_THINK_CLOSE, TOK_NL2, 785, 786, 787, 788],
                [TOK_NL, TOK_NL2, 785, 786, 787, 788, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_unmerged_3x_nl1",
                [TOK_NL, TOK_THINK_OPEN, TOK_NL, 9001, TOK_THINK_CLOSE, TOK_NL, TOK_NL, 785, 786, 787, 788],
                [TOK_NL, TOK_NL, TOK_NL, 785, 786, 787, 788, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_bpe_nl3_1tok_reply",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 777],
                [TOK_NL3, 777, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_on_bpe_nl3_stored_im_end",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 777, TOK_IM_END],
                [TOK_NL3, 777, TOK_IM_END, TOK_NL],
                0,
                {},
            ),
            (
                "think_on_crlf_merged",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 785, 786, 787, 788],
                [TOK_CRLF2, 785, 786, 787, 788, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_off_empty_closed_1tok_nl2",
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE, TOK_NL2, 1501, 1502, 1503, 1504],
                [1501, 1502, 1503, 1504, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_off_empty_closed_2tok_nl1",
                [TOK_THINK_OPEN, TOK_NL, TOK_NL, TOK_THINK_CLOSE, TOK_NL, TOK_NL, 1601, 1602, 1603],
                [1601, 1602, 1603, TOK_IM_END],
                0,
                {},
            ),
            (
                "think_off_verbatim_inplace",
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE, TOK_NL2, 1501, 1502],
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE, TOK_NL2, 1501, 1502, TOK_IM_END],
                0,
                {},
            ),
            (
                "default_think_ids_fallback_nl3",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 785, 786, 787, 788],
                [TOK_NL3, 785, 786, 787, 788, TOK_IM_END],
                0,
                {"zero_think_cfg": True},
            ),
            # --- Negative controls: MUST conservatively dump (1) ---
            (
                "neg_different_reply",
                [TOK_THINK_OPEN, TOK_THINK_CLOSE, TOK_NL, 501, 502, 503, 504],
                [801, 802, 803, 804],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_unclosed_think",
                [TOK_THINK_OPEN, 9001, 9002],
                [9001, 9002],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_user_turn_divergence",
                [TOK_THINK_OPEN, TOK_THINK_CLOSE, TOK_NL, 501, 502],
                [501, 502, TOK_IM_END],
                1,
                {"diverge_at": 1100, "expect_common": 1100},
            ),
            (
                "neg_ns_salt_mismatch",
                [TOK_THINK_OPEN, TOK_THINK_CLOSE, 501, 502],
                [501, 502],
                1,
                {"ns_salt": 99, "expect_common": 0},
            ),
            (
                "neg_loop_t_mismatch",
                [TOK_THINK_OPEN, TOK_THINK_CLOSE, 501, 502],
                [501, 502],
                1,
                {"loop_t": 2, "expect_common": 0},
            ),
            (
                "neg_multimodal_mismatch",
                [TOK_THINK_OPEN, TOK_THINK_CLOSE, 501, 502],
                [501, 502],
                1,
                {"vis_n_images": 1, "expect_common": 0},
            ),
            (
                "neg_exact_rewind_at_think",
                [TOK_THINK_OPEN],
                [TOK_THINK_OPEN],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_exact_rewind_at_nl_before_think",
                [TOK_NL, TOK_THINK_OPEN, TOK_THINK_CLOSE, TOK_NL2, 501, 502],
                [TOK_NL],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_switch_think_true_to_false",
                [TOK_THINK_OPEN, TOK_NL, 9001, TOK_THINK_CLOSE, TOK_NL2, 1501],
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE, TOK_NL2],
                1,
                {"expect_common": 1201},
            ),
            (
                "neg_switch_think_false_to_true",
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE, TOK_NL2, 1501, 1502],
                [TOK_THINK_OPEN, TOK_NL],
                1,
                {"expect_common": 1201},
            ),
            (
                "neg_empty_eos_immediately_after_close",
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE],
                [TOK_IM_END, TOK_NL],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_empty_eos_after_nl2_stripped",
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE, TOK_NL2],
                [TOK_IM_END, TOK_NL],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_empty_eos_after_nl2_echoed_nl2",
                [TOK_THINK_OPEN, TOK_NL2, TOK_THINK_CLOSE, TOK_NL2],
                [TOK_NL2, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_empty_eos_stored_im_end",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, TOK_IM_END],
                [TOK_NL3, TOK_IM_END, TOK_NL],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_non_nl_prepended_toff0",
                [TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 501, 502, 503, 504],
                [888, 501, 502, 503, 504, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_non_nl_replacing_nl_toff1",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 501, 502, 503, 504],
                [888, 501, 502, 503, 504, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_non_nl_live_before_think_toff1",
                [888, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 501, 502, 503, 504],
                [TOK_NL3, 501, 502, 503, 504, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_deleted_first_reply_token",
                [TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 501, 502, 503, 504],
                [502, 503, 504, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_merged_nl_then_think_open",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, TOK_THINK_OPEN, 502],
                [TOK_NL3, TOK_THINK_OPEN, 502, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_truncated_32b_nl_token",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 501, 502, 503, 504],
                [TOK_NL_TRUNC, 501, 502, 503, 504, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_gt2_unmerged_live_newlines",
                [TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL, TOK_NL, TOK_NL, 501, 502, 503, 504],
                [501, 502, 503, 504, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
            (
                "neg_1tok_reply_not_followed_by_im_end",
                [TOK_NL, TOK_THINK_OPEN, 9001, TOK_THINK_CLOSE, TOK_NL2, 777],
                [TOK_NL3, 777, 888, TOK_IM_END],
                1,
                {"expect_common": 1200},
            ),
        ]

        n_cases = len(cases)
        case_asm = []
        for idx, (cname, live_tail, prompt_tail, _exp, opts) in enumerate(cases):
            lines = [f"    ; Case {idx}: {cname}", "    call    fill_common"]
            if opts.get("zero_think_cfg"):
                lines.append("    mov     dword [rel g_http_srv + HSRV_TOK_THINK_OPEN], 0")
                lines.append("    mov     dword [rel g_http_srv + HSRV_TOK_THINK_CLOSE], 0")
            else:
                lines.append(f"    mov     dword [rel g_http_srv + HSRV_TOK_THINK_OPEN], {TOK_THINK_OPEN}")
                lines.append(f"    mov     dword [rel g_http_srv + HSRV_TOK_THINK_CLOSE], {TOK_THINK_CLOSE}")
            if "diverge_at" in opts:
                lines.append(f"    mov     dword [rel prompt_buf + {opts['diverge_at']}*4], 99999")
            if "loop_t" in opts:
                lines.append(f"    mov     dword [rel g_loop_req_t_override], {opts['loop_t']}")
            if "vis_n_images" in opts:
                lines.append(f"    mov     dword [rel g_vis_n_images], {opts['vis_n_images']}")
            lines.append("    lea     rdi, [rel srv_live_toks + 1200*4]")
            for off, tok in enumerate(live_tail):
                lines.append(f"    mov     dword [rdi + {off * 4}], {tok}")
            lines.append(f"    mov     dword [rel srv_live_len], {1200 + len(live_tail)}")
            lines.append("    lea     rdi, [rel prompt_buf + 1200*4]")
            for off, tok in enumerate(prompt_tail):
                lines.append(f"    mov     dword [rdi + {off * 4}], {tok}")
            lines.append("    mov     qword [rel m_last_common], -1")
            lines.append(f"    mov     edi, {1200 + len(prompt_tail)}")
            lines.append(f"    mov     esi, {opts.get('ns_salt', 42)}")
            lines.append("    call    run_eo")
            lines.append(f"    mov     [rel m_out + {idx * 16}], rax")
            lines.append("    mov     rcx, [rel m_last_common]")
            lines.append(f"    mov     [rel m_out + {idx * 16 + 8}], rcx")
            case_asm.append("\n".join(lines))

        # Wrap pc_evict_policy_should_dump so we verify both 16B stack alignment and
        # exact preservation of common_len (r8d) on every fallback call.
        eo_block_wrapped = eo_block.replace(
            "call    pc_evict_policy_should_dump",
            "call    wrap_pc_evict_policy_should_dump",
        )

        asm_src = f"""bits 64
default rel
%define PFX_SLF_PROMPT_END          (1 << 3)
%define HTTP_TOK_THINK_OPEN_DEF     {TOK_THINK_OPEN}
%define HTTP_TOK_THINK_CLOSE_DEF    {TOK_THINK_CLOSE}
%define HSRV_TOK_THINK_OPEN         160
%define HSRV_TOK_THINK_CLOSE        164
%define SYS_write                   1
%define SYS_exit_group              231

%include "serving_safety.inc"

section .bss
alignb 64
g_pc_evict_only:            resd 1
g_pc_min_tokens:            resd 1
g_loop_req_t_override:      resd 1
g_vis_n_images:             resd 1
g_vis_rope_delta:           resd 1
g_df2_ring_synced:          resd 1
g_pfx_last_cached_toks:     resd 1
g_pfx_last_df2_restored:    resd 1
srv_tok_im_end:             resd 1
srv_live_valid:             resd 1
srv_live_len:               resd 1
srv_live_parent:            resd 1
srv_live_df2_synced:        resd 1
srv_live_rope_delta:        resd 1
srv_live_loop_t:            resd 1
srv_live_is_mm:             resd 1
alignb 8
srv_live_ns_salt:           resq 1
g_http_srv:                 resb 256
srv_live_toks:              resd 2048
prompt_buf:                 resd 2048
m_save_cnt:                 resd 1
alignb 8
m_last_common:              resq 1
m_out:                      resq {n_cases * 2}

section .text
fail_code:
    mov     eax, SYS_exit_group
    syscall

%macro CHECK_ENTRY_ALIGN16 1
    mov     rax, rsp
    and     rax, 15
    cmp     rax, 8
    je      %%ok
    mov     edi, %1
    jmp     fail_code
%%ok:
%endmacro

; Mock tok_decode_to_buf(edi=tok, rsi=dst, edx=cap) -> eax=bytes_written
; Checks strict System V ABI 16B stack alignment and clobbers all caller-saved GPRs.
tok_decode_to_buf:
    CHECK_ENTRY_ALIGN16 101
    cmp     edi, {TOK_NL}
    je      .nl1
    cmp     edi, {TOK_NL2}
    je      .nl2
    cmp     edi, {TOK_NL3}
    je      .nl3
    cmp     edi, {TOK_NL4}
    je      .nl4
    cmp     edi, {TOK_CRLF2}
    je      .crlf2
    cmp     edi, {TOK_NL_TRUNC}
    je      .nl_trunc
    ; Any other token -> non-newline ASCII "tok"
    cmp     edx, 3
    jb      .zero
    mov     byte [rsi + 0], 't'
    mov     byte [rsi + 1], 'o'
    mov     byte [rsi + 2], 'k'
    mov     eax, 3
    jmp     .clobber
.nl1:
    mov     byte [rsi], 10
    mov     eax, 1
    jmp     .clobber
.nl2:
    mov     word [rsi], 0x0A0A
    mov     eax, 2
    jmp     .clobber
.nl3:
    mov     word [rsi], 0x0A0A
    mov     byte [rsi + 2], 10
    mov     eax, 3
    jmp     .clobber
.nl4:
    mov     dword [rsi], 0x0A0A0A0A
    mov     eax, 4
    jmp     .clobber
.crlf2:
    mov     dword [rsi], 0x0A0D0A0D
    mov     eax, 4
    jmp     .clobber
.nl_trunc:
    mov     ecx, edx
    xor     r8d, r8d
.tlp:
    cmp     r8d, ecx
    jae     .tdn
    mov     byte [rsi + r8], 10
    inc     r8d
    jmp     .tlp
.tdn:
    mov     eax, ecx
    jmp     .clobber
.zero:
    xor     eax, eax
.clobber:
    mov     rcx, 0x1111111111111111
    mov     rdx, 0x2222222222222222
    mov     rsi, 0x3333333333333333
    mov     rdi, 0x4444444444444444
    mov     r8,  0x5555555555555555
    mov     r9,  0x6666666666666666
    mov     r10, 0x7777777777777777
    mov     r11, 0x8888888888888888
    ret

wrap_pc_evict_policy_should_dump:
    CHECK_ENTRY_ALIGN16 102
    mov     eax, r8d
    mov     [rel m_last_common], rax
    jmp     pc_evict_policy_should_dump

q38_pfx_save_checkpoint:
    CHECK_ENTRY_ALIGN16 103
    inc     dword [rel m_save_cnt]
    xor     eax, eax
    ret

{helper_block}

; run_eo(edi=n_prompt, rsi=ns_salt) -> eax = save_cnt_delta (0=skipped, 1=dumped)
run_eo:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                         ; 6 pushes + ret + 72 = 128B (16B aligned)
    mov     r12d, edi
    mov     [rsp + 24], rsi
    mov     ebx, [rel m_save_cnt]
    mov     rbp, 0xCAFEBABE00000001
    mov     r13, 0xCAFEBABE00000002
    mov     r14, 0xCAFEBABE00000003
    mov     r15, 0xCAFEBABE00000004
{eo_block_wrapped}
.sho_pfx_urc_lookup:
.sho_find_sem_ckpt:
    mov     rcx, 0xCAFEBABE00000001
    cmp     rbp, rcx
    jne     .bad_csr
    mov     eax, [rel m_save_cnt]
    sub     eax, ebx
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.bad_csr:
    mov     edi, 104
    jmp     fail_code

fill_common:
    lea     r8, [rel srv_live_toks]
    lea     r9, [rel prompt_buf]
    xor     ecx, ecx
.lp:
    lea     eax, [ecx + 100]
    mov     [r8 + rcx*4], eax
    mov     [r9 + rcx*4], eax
    inc     ecx
    cmp     ecx, 1200
    jb      .lp
    mov     dword [rel srv_live_valid], 1
    mov     qword [rel srv_live_ns_salt], 42
    mov     dword [rel srv_live_loop_t], 1
    mov     dword [rel srv_live_is_mm], 0
    mov     dword [rel g_loop_req_t_override], 1
    mov     dword [rel g_vis_n_images], 0
    ret

global _start
_start:
    and     rsp, -16
    mov     dword [rel g_pc_evict_only], 1
    mov     dword [rel g_pc_min_tokens], 1024
    mov     dword [rel srv_tok_im_end], {TOK_IM_END}

{chr(10).join(case_asm)}

    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [rel m_out]
    mov     edx, {n_cases * 16}
    syscall
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            raw = _build_and_run_nasm(Path(td), "t_urc_think_strip_guard", asm_src)
        vals = struct.unpack(f"<{n_cases * 2}q", raw)
        for idx, (cname, _lt, _pt, expected_dump, opts) in enumerate(cases):
            got_dump = vals[idx * 2]
            got_common = vals[idx * 2 + 1]
            with self.subTest(case=idx, name=cname):
                self.assertEqual(got_dump, expected_dump)
                if "expect_common" in opts:
                    self.assertEqual(got_common, opts["expect_common"])
                else:
                    self.assertEqual(got_common, -1)

    def test_async_kv_poll_and_fence_stack_alignment(self) -> None:
        raw_scale = SCALE_INC.read_text(encoding="utf-8")
        s_idx = raw_scale.index("q38_async_kv_poll_hook:\n")
        e_idx = raw_scale.index("q38_tp_asym_probe:\n", s_idx)
        block = raw_scale[s_idx:e_idx]

        asm_src = f"""bits 64
default rel
%define AKVS_ACTIVE         0
%define SYS_write           1
%define SYS_exit_group      231

section .bss
alignb 8
g_akv_in_poll:              resd 1
g_async_kv_st:              resb 64
g_async_kv_ops:             resb 64
alignb 8
g_gpu_wait_poll_fn:         resq 1
m_poll_ret:                 resd 1
m_fence_ret:                resd 1
m_poll_calls:               resd 1
m_fence_calls:              resd 1
alignb 8
m_out:                      resq 10

section .text
fail_code:
    mov     eax, SYS_exit_group
    syscall

%macro CHECK_ENTRY_ALIGN16 1
    mov     rax, rsp
    and     rax, 15
    cmp     rax, 8
    je      %%ok
    mov     edi, %1
    jmp     fail_code
%%ok:
%endmacro

pr7_async_kv_poll:
    CHECK_ENTRY_ALIGN16 201
    cmp     dword [rel g_akv_in_poll], 1
    je      .in_ok
    mov     edi, 202
    jmp     fail_code
.in_ok:
    inc     dword [rel m_poll_calls]
    mov     eax, [rel m_poll_ret]
    ; Poison EFLAGS opposite to eax sign to prove caller executes test eax, eax after add rsp, 8
    xor     ecx, ecx
    cmp     ecx, 1
    ret

pr7_async_kv_fence:
    CHECK_ENTRY_ALIGN16 203
    cmp     dword [rel g_akv_in_poll], 1
    je      .fin_ok
    mov     edi, 204
    jmp     fail_code
.fin_ok:
    inc     dword [rel m_fence_calls]
    mov     eax, [rel m_fence_ret]
    ret

{block}

global _start
_start:
    and     rsp, -16

    ; 1. Poll active + positive return (1) -> stays armed, g_akv_in_poll reset to 0
    mov     dword [rel g_akv_in_poll], 0
    mov     dword [rel g_async_kv_st + AKVS_ACTIVE], 1
    mov     qword [rel g_gpu_wait_poll_fn], 0x12345678
    mov     dword [rel m_poll_ret], 1
    call    q38_async_kv_poll_hook
    mov     rax, [rel g_gpu_wait_poll_fn]
    mov     [rel m_out + 0], rax
    mov     eax, [rel g_akv_in_poll]
    mov     [rel m_out + 8], rax

    ; 2. Poll active + zero return (0) -> disarms poll hook
    mov     dword [rel m_poll_ret], 0
    call    q38_async_kv_poll_hook
    mov     rax, [rel g_gpu_wait_poll_fn]
    mov     [rel m_out + 16], rax

    ; 3. Poll active + negative return (-1) -> disarms poll hook
    mov     qword [rel g_gpu_wait_poll_fn], 0x12345678
    mov     dword [rel m_poll_ret], -1
    call    q38_async_kv_poll_hook
    mov     rax, [rel g_gpu_wait_poll_fn]
    mov     [rel m_out + 24], rax

    ; 4. Poll re-entrancy guard (g_akv_in_poll=1) -> skips call & keeps hook armed
    mov     qword [rel g_gpu_wait_poll_fn], 0x12345678
    mov     dword [rel g_akv_in_poll], 1
    call    q38_async_kv_poll_hook
    mov     eax, [rel m_poll_calls]
    mov     [rel m_out + 32], rax
    mov     rax, [rel g_gpu_wait_poll_fn]
    mov     [rel m_out + 40], rax

    ; 5. Fence inactive -> disarms hook, skips call, returns 0
    mov     dword [rel g_akv_in_poll], 0
    mov     dword [rel g_async_kv_st + AKVS_ACTIVE], 0
    call    q38_pfx_async_fence
    movsxd  rax, eax
    mov     [rel m_out + 48], rax

    ; 6. Fence active + error return (-1) -> propagates eax=-1, resets g_akv_in_poll
    mov     dword [rel g_async_kv_st + AKVS_ACTIVE], 1
    mov     dword [rel m_fence_ret], -1
    call    q38_pfx_async_fence
    movsxd  rax, eax
    mov     [rel m_out + 56], rax
    mov     eax, [rel g_akv_in_poll]
    mov     [rel m_out + 64], rax

    ; 7. Fence active + ok return (0) -> total fence calls == 2
    mov     dword [rel m_fence_ret], 0
    call    q38_pfx_async_fence
    mov     eax, [rel m_fence_calls]
    mov     [rel m_out + 72], rax

    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [rel m_out]
    mov     edx, 80
    syscall
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            raw = _build_and_run_nasm(Path(td), "t_async_kv_abi", asm_src)
        self.assertEqual(
            struct.unpack("<10q", raw),
            (
                0x12345678,  # 1. stays armed on poll > 0
                0,           # 1. g_akv_in_poll reset
                0,           # 2. disarmed on poll == 0
                0,           # 3. disarmed on poll < 0
                3,           # 4. poll call count unchanged by re-entrant call
                0x12345678,  # 4. hook untouched on re-entrant call
                0,           # 5. fence inactive returns 0
                -1,          # 6. fence propagates eax == -1
                0,           # 6. g_akv_in_poll reset
                2,           # 7. fence called twice
            ),
        )


if __name__ == "__main__":
    unittest.main()
