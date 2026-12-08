# SPDX-License-Identifier: MIT
"""Unit tests for URC penultimate + last <|im_end|> + 1 turn-boundary checkpoints.

Assembles and executes the real x86-64 NASM fragments from
``engine/qwen38/serve_runtime.inc`` (single-slot server) and
``engine/qwen38/serve_concurrent.inc`` (Stage-0 concurrent server) to verify:
  1. Multi-turn prompts save BOTH penultimate and last ``<|im_end|> + 1``
     boundaries in ascending order.
  2. The last checkpoint receives the penultimate checkpoint's returned slot ID
     as its COW ``parent_slot`` (zero duplicate parent KV blocks).
  3. Penultimate checkpoints strictly enforce ``pos >= 64``, ``pos > restored_len``,
     ``pos < n_prompt``, and distinctness from ``last_sem_ckpt_pos``.
  4. Single-turn prompts, ``<|im_end|>`` at the final token, 3+ turn prompts,
     and coalescing divergence checkpoint overlap all promote cleanly.
  5. Stage-0 concurrent server clears ``g_df2_ring_synced`` on early penultimate
     checkpoints when ``n_prompt > SRV_DF2_WIN`` so stale DF2 ring entries are
     never marked synced.
"""
from __future__ import annotations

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
CONC_INC = QWEN38_DIR / "serve_concurrent.inc"

TOK_IM_END = 248046
PFX_INVALID_ID = 0xFFFFFFFF


def _build_and_run_nasm(td: Path, name: str, asm_src: str) -> bytes:
    nasm = shutil.which("nasm")
    ld = shutil.which("ld")
    if not nasm or not ld:
        raise unittest.SkipTest("nasm and ld are required for live x86-64 tests")
    src = td / f"{name}.asm"
    obj = td / f"{name}.o"
    exe = td / name
    src.write_text(asm_src.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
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
        raise AssertionError(f"{name} exited with {run.returncode}; stderr={run.stderr!r}")
    return run.stdout


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux x86-64 static ELF test")
class TestUrcPenultimateCheckpoint(unittest.TestCase):
    def test_serve_runtime_penultimate_and_last_boundary_checkpoints(self) -> None:
        raw = SERVE_INC.read_text(encoding="utf-8")
        plan_s = raw.index(".sho_find_sem_ckpt:\n")
        plan_e = raw.index(".sho_prefill_go:\n", plan_s)
        plan_block = raw[plan_s:plan_e]

        loop_s = raw.index(".sho_pp_lp:\n")
        loop_e = raw.index(".sho_pp_err:\n", loop_s)
        loop_block = raw[loop_s:loop_e]

        # (name, n_prompt, restored_len, im_end_indices, coal_pos, expected_saves)
        # expected_saves: list of (pos, parent_slot, flags)
        cases = [
            # Multi-turn: system(10), T1_user(500), T1_asst(1200), T2_user(1280), n=1286
            # Expect penultimate = 1201 (parent=INVALID -> slot 10) and last = 1281 (parent=10 -> slot 11).
            ("multiturn_cow_chain", 1286, 0, [10, 500, 1200, 1280], 0, [(1201, PFX_INVALID_ID, 1), (1281, 10, 1)]),
            # 2-turn where system prompt >= 64: system(63 -> pos 64), user(140 -> pos 141), n=146
            ("exact_min_64_boundary", 146, 0, [63, 140], 0, [(64, PFX_INVALID_ID, 1), (141, 10, 1)]),
            # Penultimate < 64 (idx=62 -> pos=63): skipped; only last=141 fires!
            ("below_min_64_skipped", 146, 0, [62, 140], 0, [(141, PFX_INVALID_ID, 1)]),
            # Single <|im_end|>: only last fires
            ("single_turn", 300, 0, [294], 0, [(295, PFX_INVALID_ID, 1)]),
            # No <|im_end|>: zero saves
            ("no_im_end", 300, 0, [], 0, []),
            # Warm hit at restored_len=1201: T1_asst (idx=1200) is NOT re-saved; only T2_user(1281) fires
            ("warm_hit_skips_restored", 1286, 1201, [10, 500, 1200, 1280], 0, [(1281, 7, 1)]),
            # Warm hit at restored_len=501 with TWO newer turns (1200, 1280): both fire, chained off slot 7
            ("warm_hit_two_new_turns", 1286, 501, [10, 500, 1200, 1280], 0, [(1201, 7, 1), (1281, 10, 1)]),
            # Last <|im_end|> is very last token (idx=n-1): prompt-end covers last, penultimate still fires!
            ("trailing_im_end_keeps_penult", 800, 0, [600, 799], 0, [(601, PFX_INVALID_ID, 1)]),
            # Coalescing divergence lands exactly on penultimate (1201): combined flags=COALESCE|SEMANTIC (5)
            # AND deferred last (1281) STILL fires with COW parent=10!
            ("coalesce_overlap_promotes_last", 1286, 0, [1200, 1280], 1201, [(1201, PFX_INVALID_ID, 5), (1281, 10, 1)]),
        ]

        # Build compact static case invocations
        call_lines = []
        for idx, (cname, n_prompt, restored, im_ends, coal_pos, _) in enumerate(cases):
            init_parent = PFX_INVALID_ID if restored == 0 else 7
            call_lines.append(f"    ; case {idx}: {cname}")
            call_lines.append(f"    mov edi, {n_prompt}")
            call_lines.append("    call clear_prompt")
            for pos in im_ends:
                call_lines.append(f"    mov dword [prompt_buf + {pos}*4], {TOK_IM_END}")
            call_lines.append(f"    mov dword [rel m_coal_target], {coal_pos}")
            call_lines.append(f"    mov dword [rel srv_coal_active], {1 if coal_pos else 0}")
            call_lines.append(f"    mov edi, {n_prompt}")
            call_lines.append(f"    mov esi, {restored}")
            call_lines.append(f"    mov edx, {init_parent}")
            call_lines.append("    call run_case")
            call_lines.append("    call emit_log")

        asm_src = f"""bits 64
default rel
%define PC_WHY_RELEASE    1
%define PFX_SLF_SEMANTIC  1
%define PFX_SLF_COALESCE  4
%define PFX_INVALID_ID    0xFFFFFFFF
%define HAVE_PF_SKIP_TAIL 1

section .data
srv_tok_im_end:   dd {TOK_IM_END}
g_pfx_active:     dd 1
g_pc_evict_only:  dd 0
g_pc_min_tokens:  dd 64

section .bss
align 16
prompt_buf:          resd 4096
g_coal_ctx:          resb 64
srv_coal_active:     resd 1
srv_coal_last_poll:  resd 1
g_sampling_active:   resd 1
g_pf_skip_tail:      resd 1
g_tp1_mode:          resd 1
m_coal_target:       resd 1
m_next_slot:         resd 1
m_log_cnt:           resd 1
m_log_entries:       resd 3 * 16   ; (pos, parent, flags)

section .text
global _start

pc_evict_policy_should_dump:
    mov eax, 1
    ret

q38_loop_clip_prefill_chunk:
    mov eax, esi
    ret

q38_forward_batch:
    xor eax, eax
    ret

q38_df2_ingest_tap_slice:
    ret

srv_coal_poll_and_drain:
    ret

coal_advance_prefill:
    ret

coal_next_ckpt:
    mov eax, [rel m_coal_target]
    ret

coal_on_ckpt_saved:
    cmp esi, [rel m_coal_target]
    jne .coc_done
    mov dword [rel m_coal_target], 0
.coc_done:
    ret

q38_pfx_save_checkpoint:
q38_pfx_save_checkpoint_async:
    ; rsi = pos, rcx = parent_slot, r8 = flags
    mov eax, [rel m_log_cnt]
    cmp eax, 16
    jae .ps_oom
    imul r9d, eax, 12
    lea r10, [rel m_log_entries]
    mov [r10 + r9 + 0], esi
    mov [r10 + r9 + 4], ecx
    mov [r10 + r9 + 8], r8d
    inc eax
    mov [rel m_log_cnt], eax
    mov eax, [rel m_next_slot]
    inc dword [rel m_next_slot]
    ret
.ps_oom:
    mov eax, -1
    ret

clear_prompt:
    xor ecx, ecx
    lea r8, [rel prompt_buf]
.cp_lp:
    cmp ecx, edi
    jae .cp_done
    mov dword [r8 + rcx*4], 100
    inc ecx
    jmp .cp_lp
.cp_done:
    ret

; run_case(edi=n_prompt, esi=restored_len, edx=init_parent)
run_case:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 152
    mov r12d, edi
    mov [rsp + 8], edi
    mov [rsp + 12], esi
    mov qword [rsp + 24], 0
    mov [rsp + 52], edx
    mov dword [rsp + 60], 0
    mov dword [rsp + 72], 0
    mov dword [rsp + 112], 0
    mov dword [rel m_log_cnt], 0
    mov dword [rel m_next_slot], 10
    mov [rel srv_coal_last_poll], esi
{plan_block}
.sho_prefill_go:
    mov ebx, [rsp + 12]
{loop_block}
.sho_pp_err:
    mov eax, 60
    mov edi, 2
    syscall
.sho_pp_done:
    add rsp, 152
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

emit_log:
    ; write u32 count, then count * (u32 pos, u32 parent, u32 flags)
    mov eax, 1
    mov edi, 1
    lea rsi, [rel m_log_cnt]
    mov edx, 4
    syscall
    mov edx, [rel m_log_cnt]
    test edx, edx
    jz .el_done
    imul edx, edx, 12
    mov eax, 1
    mov edi, 1
    lea rsi, [rel m_log_entries]
    syscall
.el_done:
    ret

_start:
{chr(10).join(call_lines)}
    mov eax, 60
    xor edi, edi
    syscall
"""
        with tempfile.TemporaryDirectory(prefix="urc_penult_srv_") as td:
            out = _build_and_run_nasm(Path(td), "test_penult_srv", asm_src)

        off = 0
        for cname, _, _, _, _, expected in cases:
            (cnt,) = struct.unpack_from("<I", out, off)
            off += 4
            got = []
            for _ in range(cnt):
                got.append(struct.unpack_from("<III", out, off))
                off += 12
            self.assertEqual(got, expected, f"case {cname}: got={got}, expected={expected}")
        self.assertEqual(off, len(out))

    def test_serve_concurrent_stage0_penultimate_and_df2_sync_gate(self) -> None:
        raw = CONC_INC.read_text(encoding="utf-8")
        plan_s = raw.index(".scpf_s0_plan_sem:\n")
        plan_e = raw.index(".scpf_init_rag:\n", plan_s)
        plan_block = raw[plan_s:plan_e]

        snap_s = raw.index("    ; Optional semantic <|im_end|> URC snapshot")
        snap_e = raw.index("    ; --- RAGGED In-Place Quantum", snap_s)
        snap_block = raw[snap_s:snap_e]

        # Test 2 prompts:
        #   Case A (n=1500 <= SRV_DF2_WIN=2048): penult=901 & last=1495 BOTH have df2_ring_synced=1.
        #   Case B (n=3000 > SRV_DF2_WIN=2048): penult=1801 (< n-64) has df2_ring_synced=0;
        #                                       last=2995 (>= n-64) has df2_ring_synced=1!
        #   Case C (n=3000, penult=2950 >= n-64, last=2995): both within tail 64 -> both synced=1.
        cases = [
            ("short_prompt_both_synced", 1500, 0, [900, 1494], [(901, PFX_INVALID_ID, 1), (1495, 20, 1)]),
            ("long_prompt_penult_unsynced", 3000, 0, [1800, 2994], [(1801, PFX_INVALID_ID, 0), (2995, 20, 1)]),
            ("long_prompt_near_tail_synced", 3000, 0, [2949, 2994], [(2950, PFX_INVALID_ID, 1), (2995, 20, 1)]),
            ("penult_below_64_ignored", 3000, 0, [40, 2994], [(2995, PFX_INVALID_ID, 1)]),
        ]

        call_lines = []
        for idx, (cname, n_prompt, cached, im_ends, _) in enumerate(cases):
            call_lines.append(f"    ; case {idx}: {cname}")
            call_lines.append(f"    mov edi, {n_prompt}")
            call_lines.append("    call clear_prompt")
            for pos in im_ends:
                call_lines.append(f"    mov dword [prompt_buf + {pos}*4], {TOK_IM_END}")
            call_lines.append(f"    mov edi, {n_prompt}")
            call_lines.append(f"    mov esi, {cached}")
            call_lines.append("    call run_conc_case")
            call_lines.append("    call emit_log")

        asm_src = f"""bits 64
default rel
%define PC_WHY_RELEASE    1
%define PFX_SLF_SEMANTIC  1
%define PFX_INVALID_ID    0xFFFFFFFF
%define SRV_DF2_WIN       2048
%define SSL_CACHED_TOKS   40
%define SSL_SEM_CKPT_POS  56
%define SSL_PARENT_SLOT   60
%define SSL_LAST_CKPT_POS 64
%define SSL_DF2_RING_OK   100
%define SSL_SEM_CKPT_NEXT 172

section .data
srv_tok_im_end:    dd {TOK_IM_END}
g_pfx_active:      dd 1
g_pc_evict_only:   dd 0
g_pc_min_tokens:   dd 64

section .bss
align 16
prompt_buf:        resd 4096
slot_mem:          resb 384
g_df2_ring_synced: resd 1
m_next_slot:       resd 1
m_log_cnt:         resd 1
m_log_entries:     resd 3 * 16   ; (pos, parent, df2_ring_synced)

section .text
global _start

pc_evict_policy_should_dump:
    mov eax, 1
    ret

q38_pfx_save_checkpoint:
    ; rsi = pos, rcx = parent_slot
    mov eax, [rel m_log_cnt]
    imul r9d, eax, 12
    lea r10, [rel m_log_entries]
    mov [r10 + r9 + 0], esi
    mov [r10 + r9 + 4], ecx
    mov r11d, [rel g_df2_ring_synced]
    mov [r10 + r9 + 8], r11d
    inc eax
    mov [rel m_log_cnt], eax
    mov eax, [rel m_next_slot]
    inc dword [rel m_next_slot]
    ret

clear_prompt:
    xor ecx, ecx
    lea r8, [rel prompt_buf]
.cp_lp:
    cmp ecx, edi
    jae .cp_done
    mov dword [r8 + rcx*4], 77
    inc ecx
    jmp .cp_lp
.cp_done:
    ret

; run_conc_case(edi=n_prompt, esi=cached)
run_conc_case:
    push rbx
    push rbp
    push r13
    push r14
    sub rsp, 24
    mov dword [rsp + 0], 0                 ; slot_id = 0 (staging slot 0)
    lea rbp, [rel slot_mem]
    lea r14, [rel prompt_buf]
    mov r13d, edi
    mov [rbp + SSL_CACHED_TOKS], esi
    mov dword [rbp + SSL_PARENT_SLOT], PFX_INVALID_ID
    mov dword [rbp + SSL_LAST_CKPT_POS], 0
    mov dword [rbp + SSL_DF2_RING_OK], 1
    mov dword [rel m_log_cnt], 0
    mov dword [rel m_next_slot], 20
{plan_block}
.scpf_started:
    mov ebx, esi
.scpf_s0_lp:
    mov eax, r13d
    sub eax, ebx
    jle .done
    cmp eax, 512
    jbe .chk_sem
    mov eax, 512
.chk_sem:
    mov ecx, [rbp + SSL_SEM_CKPT_POS]
    cmp ecx, ebx
    jle .adv
    sub ecx, ebx
    cmp eax, ecx
    jbe .adv
    mov eax, ecx
.adv:
    add ebx, eax
{snap_block}
.done:
    add rsp, 24
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret

emit_log:
    mov eax, 1
    mov edi, 1
    lea rsi, [rel m_log_cnt]
    mov edx, 4
    syscall
    mov edx, [rel m_log_cnt]
    test edx, edx
    jz .el_done
    imul edx, edx, 12
    mov eax, 1
    mov edi, 1
    lea rsi, [rel m_log_entries]
    syscall
.el_done:
    ret

_start:
{chr(10).join(call_lines)}
    mov eax, 60
    xor edi, edi
    syscall
"""
        with tempfile.TemporaryDirectory(prefix="urc_penult_conc_") as td:
            out = _build_and_run_nasm(Path(td), "test_penult_conc", asm_src)

        off = 0
        for cname, _, _, _, expected in cases:
            (cnt,) = struct.unpack_from("<I", out, off)
            off += 4
            got = []
            for _ in range(cnt):
                got.append(struct.unpack_from("<III", out, off))
                off += 12
            self.assertEqual(got, expected, f"case {cname}: got={got}, expected={expected}")
        self.assertEqual(off, len(out))


if __name__ == "__main__":
    unittest.main()
