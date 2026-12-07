#!/usr/bin/env python3
"""Static and native x86-64 tests for intermediate prefill tail lm_head skip."""
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_ASM = REPO_ROOT / "engine/qwen38/qwen38_engine.asm"
MAIN_ASM = REPO_ROOT / "engine/qwen38/main.asm"
SERVE_INC = REPO_ROOT / "engine/qwen38/serve_runtime.inc"
CONC_INC = REPO_ROOT / "engine/qwen38/serve_concurrent.inc"


def _extract_patch_helper(src):
    m = re.search(
        r"^(q38_pf_patch_sem_qmd:\n.*?\n\.qps_flush:\n.*?\n    ret)\b",
        src,
        re.M | re.S,
    )
    if not m:
        raise AssertionError("q38_pf_patch_sem_qmd not found in qwen38_engine.asm")
    return m.group(1)


class PrefillLmheadSkipStaticTests(unittest.TestCase):
    """Verify fail-closed wiring across qwen38_engine.asm and multi-chunk callers."""

    def test_engine_invariants(self):
        src = ENGINE_ASM.read_text(encoding="utf-8")
        self.assertIn("global g_pf_skip_tail", src)
        # One-shot atomic consume at entry of q38_forward_batch.
        self.assertIn("xchg    eax, [rel g_pf_skip_tail]", src)
        # Fail-closed guard requires snapshot on both ranks, both L63 QMD ptrs, and sampling off.
        self.assertIn("cmp     dword [rel g_pf_l63_snap_ok], 2", src)
        self.assertIn("cmp     qword [rel g_l63_ar2_qmd], 0", src)
        self.assertIn("cmp     qword [rel g_l63_ar2_qmd + 8], 0", src)
        # L63 AR #2 QMD carries QMD_DW11_SYSMEMBAR so RELEASE0 is globally ordered.
        l63_blk = re.search(r"^\.ar2_last_layer:\n(.*?)^\.ar2_done:", src, re.M | re.S)
        self.assertIsNotNone(l63_blk)
        self.assertIn("QMD_DW11_SYSMEMBAR", l63_blk.group(1))
        # g_pf_tail_skipped updated AFTER both ranks finish patching.
        patch_blk = re.search(
            r"call\s+q38_pf_patch_sem_qmd\n(.*?)mov\s+\[rel g_last_patched_B\]",
            src,
            re.S,
        )
        self.assertIsNotNone(patch_blk)
        body = patch_blk.group(1)
        self.assertLess(body.index("jl      .patch_rank"), body.index("g_pf_tail_skipped"))
        # PROFILE_QMD mirrors CTRL_SEM_OFF + 8 into mark 27 when tail skipped.
        self.assertIn(".pf_prof_m27_ok:", src)
        self.assertIn("g_prof_marks + 27*4", src)

    def test_multichunk_callers_set_skip_tail_only_when_intermediate(self):
        main_src = MAIN_ASM.read_text(encoding="utf-8")
        self.assertIn("%define HAVE_PF_SKIP_TAIL 1", main_src)
        self.assertIn("g_pf_skip_tail", main_src)
        self.assertIn("mov     edx, [rel g_max_seq]", main_src)
        serve_src = SERVE_INC.read_text(encoding="utf-8")
        self.assertIn(".sho_pp_sm_final:", serve_src)
        self.assertIn("mov     dword [rel g_pf_skip_tail], 1", serve_src)
        conc_src = CONC_INC.read_text(encoding="utf-8")
        self.assertIn("setl    cl", conc_src)
        self.assertIn("mov     [rel g_pf_skip_tail], ecx", conc_src)


@unittest.skipUnless(
    shutil.which("nasm") and shutil.which("ld"),
    "requires nasm and GNU ld on Linux x86-64",
)
class PrefillLmheadSkipNativeTests(unittest.TestCase):
    """Assemble and execute the real q38_pf_patch_sem_qmd code on synthetic 2-rank QMDs."""

    def _run_harness(self, profile_qmd):
        helper_src = _extract_patch_helper(ENGINE_ASM.read_text(encoding="utf-8"))
        harness = f"""
bits 64
default rel
%define G_CTRL_VA              0
%define G_LAST_QMD             8
%define G_SEM_SEQ              16
%define G_STRIDE               32
%define CTRL_SEM_OFF           0x1000
%define QMD_DW4_REL0_EN        0x00000400
%define QMD_DW4_DEP_LINK       0x00006000
%define QMD_REL0_ADDR_LO_OFF   (23 * 4)
%define QMD_REL0_ADDR_HI_OFF   (24 * 4)
%define QMD_REL0_PAYLOAD_OFF   (25 * 4)
%define QMD_REL0_STRUCT_1W     0x80000000
%define QMD_REL0_STRUCT_4W     0x00000000

section .bss
alignb 64
g_dev:                  resb (2 * G_STRIDE)
qmd_l63:                resb (2 * 256)
qmd_last:               resb (2 * 256)
g_l63_ar2_qmd:          resq 2
g_pf_tail_skipped:      resd 1
g_pf_l63_orig_dw4:      resd 2
g_pf_l63_orig_rel0_lo:  resd 2
g_pf_l63_orig_rel0_hi:  resd 2
g_pf_l63_orig_rel0_pay: resd 2
out_buf:                resd (5 * 2 * 5)   ; 5 steps x 2 ranks x {{l63_dw4, l63_lo, l63_hi, l63_pay, last_pay}}

section .text
global _start

{helper_src}

record_step:
    ; esi = step index (0..4)
    imul    eax, esi, 40
    lea     rdi, [rel out_buf]
    add     rdi, rax
    xor     ecx, ecx
.rs_lp:
    mov     rax, rcx
    shl     rax, 8
    lea     r8, [rel qmd_l63]
    add     r8, rax
    lea     r9, [rel qmd_last]
    add     r9, rax
    mov     edx, [r8 + 4*4]
    mov     [rdi + 0], edx
    mov     edx, [r8 + QMD_REL0_ADDR_LO_OFF]
    mov     [rdi + 4], edx
    mov     edx, [r8 + QMD_REL0_ADDR_HI_OFF]
    mov     [rdi + 8], edx
    mov     edx, [r8 + QMD_REL0_PAYLOAD_OFF]
    mov     [rdi + 12], edx
    mov     edx, [r9 + QMD_REL0_PAYLOAD_OFF]
    mov     [rdi + 16], edx
    add     rdi, 20
    inc     ecx
    cmp     ecx, 2
    jl      .rs_lp
    ret

run_both:
    ; edi = want_skip (0 or 1); also checks r8..r11 + rbp preservation!
    mov     r8,  0x1111111122222222
    mov     r9,  0x3333333344444444
    mov     r10, 0x5555555566666666
    mov     r11, 0x7777777788888888
    mov     rbp, 0x99999999aaaaaaaa
    xor     r13d, r13d
.rb_lp:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    call    q38_pf_patch_sem_qmd
    inc     r13d
    cmp     r13d, 2
    jl      .rb_lp
    mov     [rel g_pf_tail_skipped], edi
    ; Verify preserved regs
    mov     rax, 0x1111111122222222
    cmp     r8, rax
    jne     .clob
    mov     rax, 0x3333333344444444
    cmp     r9, rax
    jne     .clob
    mov     rax, 0x5555555566666666
    cmp     r10, rax
    jne     .clob
    mov     rax, 0x7777777788888888
    cmp     r11, rax
    jne     .clob
    mov     rax, 0x99999999aaaaaaaa
    cmp     rbp, rax
    jne     .clob
    ret
.clob:
    mov     eax, 60
    mov     edi, 42
    syscall

_start:
    ; Init fake rank 0 & rank 1 CTRL_VA (above 4 GiB to exercise hi8!) and QMD pointers
    mov     rax, 0x0000001234560000
    mov     [rel g_dev + G_CTRL_VA], rax
    mov     rax, 0x00000034789a0000
    mov     [rel g_dev + G_STRIDE + G_CTRL_VA], rax
    lea     rax, [rel qmd_last]
    mov     [rel g_dev + G_LAST_QMD], rax
    add     rax, 256
    mov     [rel g_dev + G_STRIDE + G_LAST_QMD], rax
    lea     rax, [rel qmd_l63]
    mov     [rel g_l63_ar2_qmd], rax
    add     rax, 256
    mov     [rel g_l63_ar2_qmd + 8], rax

    ; Rank 0 orig: DEP_LINK | 0x7f (plus REL0 mark 27 if PROFILE_QMD)
%ifdef PROFILE_QMD
    mov     dword [rel qmd_l63 + 4*4], (0x7f | QMD_DW4_DEP_LINK | QMD_DW4_REL0_EN)
    mov     dword [rel qmd_l63 + QMD_REL0_ADDR_LO_OFF], 0x345641b0
    mov     dword [rel qmd_l63 + QMD_REL0_ADDR_HI_OFF], 0x00000012
    mov     dword [rel qmd_l63 + QMD_REL0_PAYLOAD_OFF], 1
%else
    mov     dword [rel qmd_l63 + 4*4], (0x7f | QMD_DW4_DEP_LINK)
    mov     dword [rel qmd_l63 + QMD_REL0_ADDR_LO_OFF], 0
    mov     dword [rel qmd_l63 + QMD_REL0_ADDR_HI_OFF], 0
    mov     dword [rel qmd_l63 + QMD_REL0_PAYLOAD_OFF], 0
%endif
    ; Rank 1 orig: DEP_LINK | 0x7f (never has mark_prof REL0)
    mov     dword [rel qmd_l63 + 256 + 4*4], (0x7f | QMD_DW4_DEP_LINK)
    mov     dword [rel qmd_l63 + 256 + QMD_REL0_ADDR_LO_OFF], 0
    mov     dword [rel qmd_l63 + 256 + QMD_REL0_ADDR_HI_OFF], 0
    mov     dword [rel qmd_l63 + 256 + QMD_REL0_PAYLOAD_OFF], 0

    ; Snapshot orig fields
    xor     ecx, ecx
.sn:
    mov     rax, rcx
    shl     rax, 8
    lea     rdx, [rel qmd_l63]
    add     rdx, rax
    mov     eax, [rdx + 4*4]
    lea     r8, [rel g_pf_l63_orig_dw4]
    mov     [r8 + rcx*4], eax
    mov     eax, [rdx + QMD_REL0_ADDR_LO_OFF]
    lea     r8, [rel g_pf_l63_orig_rel0_lo]
    mov     [r8 + rcx*4], eax
    mov     eax, [rdx + QMD_REL0_ADDR_HI_OFF]
    lea     r8, [rel g_pf_l63_orig_rel0_hi]
    mov     [r8 + rcx*4], eax
    mov     eax, [rdx + QMD_REL0_PAYLOAD_OFF]
    lea     r8, [rel g_pf_l63_orig_rel0_pay]
    mov     [r8 + rcx*4], eax
    inc     ecx
    cmp     ecx, 2
    jl      .sn

    ; Step 0: 0 -> 0 (normal)
    xor     edi, edi
    call    run_both
    mov     esi, 0
    call    record_step

    ; Step 1: 0 -> 1 (detach tail, first intermediate chunk)
    mov     edi, 1
    call    run_both
    mov     esi, 1
    call    record_step

    ; Step 2: 1 -> 1 (stay detached, second intermediate chunk)
    mov     edi, 1
    call    run_both
    mov     esi, 2
    call    record_step

    ; Step 3: 1 -> 0 (restore tail unconditionally, final chunk)
    xor     edi, edi
    call    run_both
    mov     esi, 3
    call    record_step

    ; Step 4: defensive null g_l63_ar2_qmd[0] -> falls back to qmd_last
    mov     qword [rel g_l63_ar2_qmd], 0
    mov     edi, 1
    call    run_both
    mov     esi, 4
    call    record_step

    ; write(1, out_buf, 200) + exit(0)
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel out_buf]
    mov     edx, 200
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        with tempfile.TemporaryDirectory(prefix="pf_skip_") as td:
            tdp = Path(td)
            asm_p = tdp / "h.asm"
            obj_p = tdp / "h.o"
            bin_p = tdp / "h"
            asm_p.write_text(harness, encoding="utf-8")
            cmd = ["nasm", "-Werror", "-f", "elf64"]
            if profile_qmd:
                cmd.append("-DPROFILE_QMD")
            cmd += ["-o", str(obj_p), str(asm_p)]
            subprocess.check_call(cmd)
            subprocess.check_call(["ld", "-static", "-nostdlib", "-o", str(bin_p), str(obj_p)])
            raw = subprocess.check_output([str(bin_p)])
        self.assertEqual(len(raw), 200)
        vals = struct.unpack("<50I", raw)
        return [[vals[(s * 2 + r) * 5:(s * 2 + r + 1) * 5] for r in range(2)] for s in range(5)]

    def test_state_transitions_release_and_profile(self):
        for prof in (False, True):
            with self.subTest(profile_qmd=prof):
                steps = self._run_harness(prof)
                hi_flag = 0x00000000 if prof else 0x80000000
                r0_orig = (0x647F, 0x345641B0, 0x12, 1) if prof else (0x607F, 0, 0, 0)
                r1_orig = (0x607F, 0, 0, 0)

                # Step 0 (0 -> 0): L63 untouched, G_LAST_QMD payload = 1.
                self.assertEqual(steps[0][0], (*r0_orig, 1))
                self.assertEqual(steps[0][1], (*r1_orig, 1))
                # Step 1 (0 -> 1): DEP_LINK cleared, REL0_EN set -> CTRL_SEM_OFF, payload = 2; last stays 1.
                self.assertEqual(steps[1][0], (0x047F, 0x34561000, 0x12 | hi_flag, 2, 1))
                self.assertEqual(steps[1][1], (0x047F, 0x789A1000, 0x34 | hi_flag, 2, 1))
                # Step 2 (1 -> 1): payload bumped to 3 on L63 only.
                self.assertEqual(steps[2][0], (0x047F, 0x34561000, 0x12 | hi_flag, 3, 1))
                self.assertEqual(steps[2][1], (0x047F, 0x789A1000, 0x34 | hi_flag, 3, 1))
                # Step 3 (1 -> 0): L63 restored bit-for-bit to orig; G_LAST_QMD payload = 4.
                self.assertEqual(steps[3][0], (*r0_orig, 4))
                self.assertEqual(steps[3][1], (*r1_orig, 4))
                # Step 4 (defensive null L63 on rank 0): rank 0 falls back to G_LAST_QMD payload = 5.
                self.assertEqual(steps[4][0], (*r0_orig, 5))
                self.assertEqual(steps[4][1], (0x047F, 0x789A1000, 0x34 | hi_flag, 5, 4))


if __name__ == "__main__":
    unittest.main()
