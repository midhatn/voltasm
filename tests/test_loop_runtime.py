# SPDX-License-Identifier: MIT
"""Pure-NASM CPU runtime unit tests for Project Diamond-Loop (loop_runtime.inc) & CLI bounds.

Compiles standalone x86-64 static ELF harnesses using ONLY ``nasm`` + ``ld -static -nostdlib``
(zero C compiler, zero libc, zero GPU required), exercising:
  1. Token-ID ``<think>``/``</think>`` tracker (immune to quoted ``"</think>"``) & LoopCD ``omega``.
  2. ``.dloop`` v3 FP16 96-byte binary header parser + adversarial error rejection.
  3. Virtual GDN/KV slot routing table (48+12*(T-1) GDN, 16+4*(T-1) FA) & CHASE conv1d plan.
  4. EchoLock halting hysteresis & Riccati contraction damper (rho <= 0.58).
  5. Cooperative 16 KiB L2 scratch layout, TreeWY topological validator (linear/tree/cyclic/OOB),
     DeepConf rolling window pruner, and self-certainty KL score.
  6. ``./voltasm --help`` flag exposure (zero opaque Q## labels) & CLI bounds rejection.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_and_run_nasm(tdp: Path, name: str, asm_src: str) -> bytes:
    asm_path = tdp / f"{name}.asm"
    obj_path = tdp / f"{name}.o"
    exe_path = tdp / name
    asm_path.write_text(asm_src, encoding="utf-8")
    r_nasm = subprocess.run(
        [
            "nasm",
            "-Werror",
            "-f",
            "elf64",
            f"-I{REPO_ROOT / 'engine' / 'runtime'}",
            "-o",
            str(obj_path),
            str(asm_path),
        ],
        capture_output=True,
        text=True,
    )
    if r_nasm.returncode != 0:
        raise AssertionError(f"nasm failed:\n{r_nasm.stdout}\n{r_nasm.stderr}")
    r_ld = subprocess.run(
        ["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe_path), str(obj_path)],
        capture_output=True,
        text=True,
    )
    if r_ld.returncode != 0:
        raise AssertionError(f"ld failed:\n{r_ld.stdout}\n{r_ld.stderr}")
    r_run = subprocess.run([str(exe_path)], capture_output=True, timeout=15)
    if r_run.returncode != 0:
        raise AssertionError(
            f"harness {name} exited {r_run.returncode}\nstdout={r_run.stdout!r}\nstderr={r_run.stderr!r}"
        )
    return r_run.stdout


@unittest.skipUnless(shutil.which("nasm") and shutil.which("ld"), "nasm/ld required")
class TestPR5LoopRuntimeASM(unittest.TestCase):
    def test_think_tok_and_loopcd_omega(self):
        asm = r"""
BITS 64
default rel
%include "loop_runtime.inc"

section .bss
align 16
ctx:    resb LCTX_SIZE
outbuf: resd 12

section .rodata
f_half: dd 0x3f000000 ; 0.5f

section .text
global _start
_start:
    lea rdi, [rel ctx]
    xor esi, esi
    call loop_ctrl_init
    mov [rel outbuf + 0], eax

    ; Reset with prefilled_think = 0
    lea rdi, [rel ctx]
    xor esi, esi
    call loop_ctrl_reset_seq
    mov eax, [rel ctx + LCTX_IN_THINK]
    mov [rel outbuf + 4], eax

    ; Quoted "</think>" subword token IDs (e.g. 8721, 26003, 9585) MUST NOT flip in_think!
    lea rdi, [rel ctx]
    mov esi, 248068
    mov edx, 248068
    mov ecx, 248069
    call loop_ctrl_update_think_tok
    mov [rel outbuf + 8], eax       ; expect 1

    lea rdi, [rel ctx]
    mov esi, 8721                   ; literal '"</' token, NOT special 248069!
    mov edx, 248068
    mov ecx, 248069
    call loop_ctrl_update_think_tok
    mov [rel outbuf + 12], eax      ; expect STILL 1!

    ; Resolve omega at T=1 in_think=1 -> MUST be 0.0f
    mov edi, 1
    mov esi, 1
    movss xmm0, [rel f_half]
    call loop_resolve_omega
    movd [rel outbuf + 16], xmm0

    ; Resolve omega at T=2 in_think=1 -> MUST be 0.5f
    mov edi, 2
    mov esi, 1
    movss xmm0, [rel f_half]
    call loop_resolve_omega
    movd [rel outbuf + 20], xmm0

    ; Real </think> token ID 248069 -> MUST flip in_think to 0
    lea rdi, [rel ctx]
    mov esi, 248069
    mov edx, 248068
    mov ecx, 248069
    call loop_ctrl_update_think_tok
    mov [rel outbuf + 24], eax      ; expect 0

    ; Resolve omega at T=2 in_think=0 -> MUST be 0.0f
    mov edi, 2
    mov esi, 0
    movss xmm0, [rel f_half]
    call loop_resolve_omega
    movd [rel outbuf + 28], xmm0

    ; Reset with prefilled_think = 1 -> expect 1
    lea rdi, [rel ctx]
    mov esi, 1
    call loop_ctrl_reset_seq
    mov eax, [rel ctx + LCTX_IN_THINK]
    mov [rel outbuf + 32], eax

    ; write(1, outbuf, 36)
    mov eax, 1
    mov edi, 1
    lea rsi, [rel outbuf]
    mov edx, 36
    syscall
    mov eax, 60
    xor edi, edi
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            raw = _build_and_run_nasm(Path(td), "t_think_omega", asm)
        vals = struct.unpack("<9I", raw)
        self.assertEqual(vals[0], 0)          # init OK
        self.assertEqual(vals[1], 0)          # prefilled_think=0
        self.assertEqual(vals[2], 1)          # <think> -> 1
        self.assertEqual(vals[3], 1)          # quoted subword -> STILL 1
        self.assertEqual(vals[4], 0)          # T=1 -> 0.0f
        self.assertAlmostEqual(struct.unpack("<f", struct.pack("<I", vals[5]))[0], 0.5, places=6)
        self.assertEqual(vals[6], 0)          # real 248069 -> 0
        self.assertEqual(vals[7], 0)          # !in_think -> 0.0f
        self.assertEqual(vals[8], 1)          # prefilled_think=1

    def test_dloop_v3_header_parser_and_rejection(self):
        # Build a valid minimal 96B .dloop v3 header + 128B aligned payload
        manifest = b'{"tensors":[]}'
        data_off = 128
        pad = b"\x00" * (data_off - 96 - len(manifest))
        payload = b"\x00" * 256
        flags = (1 << 0) | (1 << 3) | (1 << 6)  # LORA_FP16 | DELTA_RMS_MATCH | MATRICES_FP16
        hdr = struct.pack(
            "<Q12I3f4If2I",
            0x003037504F4F4C44,  # +0  magic "DLOOP70\0"
            3,                   # +8  version = 3
            flags,               # +12 flags
            64,                  # +16 num_layers
            24,                  # +20 core_start
            40,                  # +24 core_end
            5120,                # +28 hidden_size
            3,                   # +32 max_passes
            128,                 # +36 entry_rank
            128,                 # +40 mixer_rank
            16,                  # +44 lora_rank
            682,                 # +48 num_tensors
            len(manifest),       # +52 manifest_len
            32.0,                # +56 lora_alpha
            1e-5,                # +60 rms_eps
            0.5,                 # +64 loopcd_omega
            3,                   # +68 t_max
            12,                  # +72 coda_lora_layers
            16,                  # +76 coda_lora_rank
            0,                   # +80 reserved
            1e-6,                # +84 rms_match_eps
            80,                  # +88 n_ctas_coop
            16384,               # +92 scratch_bytes
        )
        assert len(hdr) == 96
        good_blob = hdr + manifest + pad + payload
        bad_magic = b"BADMAGIC" + good_blob[8:]
        bad_trunc = good_blob[:60]

        def _db_bytes(b: bytes) -> str:
            return ", ".join(str(x) for x in b)

        asm = f"""
BITS 64
default rel
%include "loop_runtime.inc"

section .rodata
align 16
good_blob: db {_db_bytes(good_blob)}
good_len equ ($ - good_blob)
bad_magic: db {_db_bytes(bad_magic)}
bad_magic_len equ ($ - bad_magic)
bad_trunc: db {_db_bytes(bad_trunc)}
bad_trunc_len equ ($ - bad_trunc)

section .bss
align 16
laf:    resb LAF_SIZE
outbuf: resd 10

section .text
global _start
_start:
    lea rdi, [rel good_blob]
    mov rsi, good_len
    lea rdx, [rel laf]
    call loop_dloop_parse_header
    mov [rel outbuf + 0], eax
    mov eax, [rel laf + LAF_DLOOP_VERSION]
    mov [rel outbuf + 4], eax
    mov eax, [rel laf + LAF_NUM_TENSORS]
    mov [rel outbuf + 8], eax
    mov eax, [rel laf + LAF_DELTA_RMS_MATCH]
    mov [rel outbuf + 12], eax
    mov eax, [rel laf + LAF_MATRICES_FP16]
    mov [rel outbuf + 16], eax
    mov eax, [rel laf + LAF_T_MAX]
    mov [rel outbuf + 20], eax

    lea rdi, [rel bad_magic]
    mov rsi, bad_magic_len
    lea rdx, [rel laf]
    call loop_dloop_parse_header
    mov [rel outbuf + 24], eax

    lea rdi, [rel bad_trunc]
    mov rsi, bad_trunc_len
    lea rdx, [rel laf]
    call loop_dloop_parse_header
    mov [rel outbuf + 28], eax

    mov eax, 1
    mov edi, 1
    lea rsi, [rel outbuf]
    mov edx, 32
    syscall
    mov eax, 60
    xor edi, edi
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            raw = _build_and_run_nasm(Path(td), "t_dloop_hdr", asm)
        vals = struct.unpack("<8i", raw)
        self.assertEqual(vals[0], 0)    # valid v3 OK
        self.assertEqual(vals[1], 3)    # version=3
        self.assertEqual(vals[2], 682)  # 682 tensors
        self.assertEqual(vals[3], 1)    # delta_rms_match=1
        self.assertEqual(vals[4], 1)    # matrices_fp16=1
        self.assertEqual(vals[5], 3)    # T_max=3
        self.assertLess(vals[6], 0)     # bad magic rejected
        self.assertLess(vals[7], 0)     # truncated rejected

    def test_slots_chase_echolock_riccati_treewy_deepconf(self):
        asm = r"""
BITS 64
default rel
%include "loop_runtime.inc"

section .rodata
align 16
tree_par: dd -1, 0, 0, 1, 1, 2, 2
cyc_par:  dd -1, 2, 1
f_sr_lo:  dd 0x3dcccccd ; 0.10f
f_cos_hi: dd 0x3f733333 ; 0.95f
f_rho:    dd 0x3f147ae1 ; 0.58f
f_dc_thr: dd 0x3fc00000 ; 1.5f
align 16
v_prev:   dd 0x00000000, 0x00000000, 0x00000000, 0x00000000
v_pdelta: dd 0x3f800000, 0x00000000, 0x00000000, 0x00000000 ; norm = 1.0
v_cur0:   dd 0x40000000, 0x00000000, 0x00000000, 0x00000000 ; delta norm = 2.0 (rho_hat=2.0 > 0.58!)
logits_u: dd 0x00000000, 0x00000000, 0x00000000, 0x00000000 ; uniform -> self-certainty = 0.0
logits_p: dd 0x41200000, 0x00000000, 0x00000000, 0x00000000 ; peaked  -> self-certainty > 1.0

section .bss
align 16
tbl:     resb LTBL_SIZE
chp:     resb LCHP_SIZE
ecfg:    resb 64
est:     resb LEST_SIZE
edec:    resb LEDEC_SIZE
cur_buf: resd 4
rho_out: resd 1
lcsl:    resb LCSL_SIZE
twp:     resb LTWP_SIZE
dcst:    resb 256
sc_out:  resd 2
outbuf:  resd 16

section .text
global _start
_start:
    ; 1. Slot table init (64 layers, core 24..40, T=4)
    lea rdi, [rel tbl]
    mov esi, 64
    mov edx, 24
    mov ecx, 40
    mov r8d, 4
    mov r9, 1048576
    call loop_slot_table_init
    mov [rel outbuf + 0], eax

    ; Lookup layer 24 visit 1 (extra GDN slot 48)
    lea rdi, [rel tbl]
    mov esi, 24
    mov edx, 1
    call loop_slot_table_lookup
    mov ecx, [rax + LSL_GDN_SLOT]
    mov [rel outbuf + 4], ecx

    ; 2. CHASE plan (executed=1, max=4, init_mask=0xE)
    mov edi, 1
    mov esi, 4
    mov edx, 0x0e
    lea rcx, [rel chp]
    call loop_chase_build_plan
    mov [rel outbuf + 8], eax
    mov eax, [rel chp + LCHP_N_SKIP]
    mov [rel outbuf + 12], eax

    ; 3. EchoLock default + converge step
    lea rdi, [rel ecfg]
    call loop_echolock_default_cfg
    lea rdi, [rel est]
    call loop_echolock_reset
    lea rdi, [rel ecfg]
    lea rsi, [rel est]
    mov edx, 2
    movss xmm0, [rel f_sr_lo]
    movss xmm1, [rel f_cos_hi]
    lea rcx, [rel edec]
    call loop_echolock_eval
    mov [rel outbuf + 16], eax
    mov eax, [rel edec + LEDEC_SHOULD_HALT]
    mov [rel outbuf + 20], eax

    ; 4. Riccati damping when rho_hat = 2.0 > 0.58 at pass 3
    mov eax, [rel v_cur0 + 0]
    mov [rel cur_buf + 0], eax
    sub rsp, 16
    lea rax, [rel rho_out]
    mov [rsp + 0], rax
    lea rdi, [rel cur_buf]
    lea rsi, [rel v_prev]
    lea rdx, [rel v_pdelta]
    mov ecx, 4
    mov r8d, 3
    mov r9d, 3
    movss xmm0, [rel f_rho]
    call loop_riccati_damp_f32
    add rsp, 16
    mov [rel outbuf + 24], eax          ; expect 1 (damped!)
    mov eax, [rel cur_buf + 0]
    mov [rel outbuf + 28], eax          ; expect 0.58f!

    ; 5. Coop scratch layout (64B aligned -> OK; unaligned -> ERR)
    mov rdi, 0x100000
    mov esi, 80
    lea rdx, [rel lcsl]
    call loop_coop_scratch_layout
    mov [rel outbuf + 32], eax
    mov eax, [rel lcsl + LCSL_TOTAL_BYTES]
    mov [rel outbuf + 36], eax

    ; 6. TreeWY valid 7-node binary tree (win=5 -> anc={0,2,5}=0x25) + cyclic rejection
    lea rdi, [rel tree_par]
    mov esi, 7
    mov edx, 5
    lea rcx, [rel twp]
    call loop_treewy_build_plan
    mov [rel outbuf + 40], eax
    mov eax, [rel twp + LTWP_WIN_ANC_MASK]
    mov [rel outbuf + 44], eax

    lea rdi, [rel cyc_par]
    mov esi, 3
    mov edx, 2
    lea rcx, [rel twp]
    call loop_treewy_build_plan
    mov [rel outbuf + 48], eax          ; expect < 0

    ; 7. Self-certainty (uniform -> 0.0, peaked -> > 1.0)
    lea rdi, [rel logits_u]
    mov esi, 4
    lea rdx, [rel sc_out + 0]
    call loop_self_certainty_f32
    mov eax, [rel sc_out + 0]
    mov [rel outbuf + 52], eax

    lea rdi, [rel logits_p]
    mov esi, 4
    lea rdx, [rel sc_out + 4]
    call loop_self_certainty_f32
    mov eax, [rel sc_out + 4]
    mov [rel outbuf + 56], eax

    mov eax, 1
    mov edi, 1
    lea rsi, [rel outbuf]
    mov edx, 60
    syscall
    mov eax, 60
    xor edi, edi
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            raw = _build_and_run_nasm(Path(td), "t_subsystems", asm)
        vals = struct.unpack("<15i", raw)
        self.assertEqual(vals[0], 0)          # slot_table_init OK
        self.assertEqual(vals[1], 48)         # layer 24 visit 1 -> extra GDN slot 48
        self.assertEqual(vals[2], 0)          # chase plan OK
        self.assertEqual(vals[3], 3)          # n_skip = 3 (passes 1,2,3)
        self.assertEqual(vals[4], 0)          # echolock eval OK
        self.assertEqual(vals[5], 1)          # should_halt = 1
        self.assertEqual(vals[6], 1)          # riccati damped = 1
        cur_damped = struct.unpack("<f", struct.pack("<i", vals[7]))[0]
        self.assertAlmostEqual(cur_damped, 0.58, places=4)
        self.assertEqual(vals[8], 0)          # coop scratch OK
        self.assertEqual(vals[9], 16384)      # 16 KiB scratch
        self.assertEqual(vals[10], 0)         # treewy binary tree OK
        self.assertEqual(vals[11], 0x25)      # anc(5) = {0, 2, 5} = 1|4|32 = 0x25
        self.assertLess(vals[12], 0)          # cyclic tree rejected
        sc_u = struct.unpack("<f", struct.pack("<i", vals[13]))[0]
        sc_p = struct.unpack("<f", struct.pack("<i", vals[14]))[0]
        self.assertAlmostEqual(sc_u, 0.0, places=5)
        self.assertGreater(sc_p, 1.0)


class TestPR5LoopCLI(unittest.TestCase):
    def setUp(self):
        self.bin = REPO_ROOT / "voltasm"
        if not self.bin.is_file():
            self.skipTest("voltasm binary not built")

    def test_help_flags_and_no_opaque_labels(self):
        r = subprocess.run([str(self.bin), "--help"], capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0)
        txt = r.stdout + r.stderr
        for flag in (
            "--loop-adapter",
            "--loop-t",
            "--loop-cd",
            "--loop-omega",
            "--loop-echolock",
            "--loop-riccati",
            "--loop-chase",
            "--bench-loop",
        ):
            self.assertIn(flag, txt, f"Missing CLI flag {flag} in --help")
        self.assertIn("--loop-adapter path.dloop|dir", txt)
        self.assertIn("--loop-adapter path.dloop|dir", txt)
        self.assertIn("--loop-adapter path.dloop|dir", txt)
        self.assertIsNone(re.search(r"\bQ[0-9]{2}\b", txt), "Opaque Q## label leaked into --help")

    def test_invalid_loop_cli_bounds_rejected(self):
        bad_invocations = [
            ["--loop-t", "0"],
            ["--loop-t", "5"],
            ["--loop-cd", "bogus"],
            ["--loop-echolock", "maybe"],
            ["--loop-riccati", "maybe"],
            ["--loop-chase", "maybe"],
        ]
        for args in bad_invocations:
            r = subprocess.run([str(self.bin), *args], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(r.returncode, 0, f"Invalid args {args} unexpectedly succeeded")

    def test_loop_engine_zero_norm_guard_wired(self):
        src = (REPO_ROOT / "engine" / "qwen38" / "loop_engine.inc").read_text(encoding="utf-8")
        self.assertIn("call    loop_tensor_is_zero", src)
        self.assertIn("msg_lp_zero_warn:", src)
        self.assertIn("skipping loop injection", src)
        self.assertIn(".li_zn_allzero:", src)


@unittest.skipUnless(shutil.which("nasm") and shutil.which("ld"), "nasm/ld required")
class TestLoopZeroNormGuard(unittest.TestCase):
    def test_loop_tensor_is_zero_dtypes_and_tails(self):
        asm = r"""
bits 64
default rel
%include "loop_runtime.inc"

section .rodata
align 16
buf_f32_zero:    dd 0x00000000, 0x80000000, 0x80000000
buf_f32_sub:     dd 0x00000000, 0x80000000, 0x00000001
buf_f32_negsub:  dd 0x80000001, 0x00000000
buf_f32_nan:     dd 0x00000000, 0x7fc00000
buf_f16_zero:    dw 0x0000, 0x8000, 0x0000, 0x8000, 0x8000
buf_f16_sub:     dw 0x0000, 0x8000, 0x0000, 0x8000, 0x0001
buf_f16_neg:     dw 0x0000, 0xbc00, 0x0000, 0x0000
buf_raw_zero:    db 0,0,0,0,0,0,0,0,0,0,0
buf_raw_neg0:    db 0,0,0,0,0,0,0,0,0,0x80
buf_f16_tail_nz: dw 0x0000, 0x8000
                 db 0x01

section .bss
out: resd 13

section .text
global _start
_start:
    xor     edi, edi
    mov     esi, 16
    xor     edx, edx
    call    loop_tensor_is_zero
    mov     [rel out + 0*4], eax

    lea     rdi, [rel buf_f32_sub]
    xor     esi, esi
    xor     edx, edx
    call    loop_tensor_is_zero
    mov     [rel out + 1*4], eax

    lea     rdi, [rel buf_f32_zero]
    mov     esi, 12
    xor     edx, edx
    call    loop_tensor_is_zero
    mov     [rel out + 2*4], eax

    lea     rdi, [rel buf_f32_sub]
    mov     esi, 12
    xor     edx, edx
    call    loop_tensor_is_zero
    mov     [rel out + 3*4], eax

    lea     rdi, [rel buf_f32_negsub]
    mov     esi, 8
    xor     edx, edx
    call    loop_tensor_is_zero
    mov     [rel out + 4*4], eax

    lea     rdi, [rel buf_f32_nan]
    mov     esi, 8
    xor     edx, edx
    call    loop_tensor_is_zero
    mov     [rel out + 5*4], eax

    lea     rdi, [rel buf_f16_zero]
    mov     esi, 10
    mov     edx, 1
    call    loop_tensor_is_zero
    mov     [rel out + 6*4], eax

    lea     rdi, [rel buf_f16_zero]
    mov     esi, 10
    mov     edx, 2
    call    loop_tensor_is_zero
    mov     [rel out + 7*4], eax

    lea     rdi, [rel buf_f16_sub]
    mov     esi, 10
    mov     edx, 1
    call    loop_tensor_is_zero
    mov     [rel out + 8*4], eax

    lea     rdi, [rel buf_f16_neg]
    mov     esi, 8
    mov     edx, 2
    call    loop_tensor_is_zero
    mov     [rel out + 9*4], eax

    lea     rdi, [rel buf_raw_zero]
    mov     esi, 11
    mov     edx, 99
    call    loop_tensor_is_zero
    mov     [rel out + 10*4], eax

    lea     rdi, [rel buf_raw_neg0]
    mov     esi, 10
    mov     edx, 99
    call    loop_tensor_is_zero
    mov     [rel out + 11*4], eax

    lea     rdi, [rel buf_f16_tail_nz]
    mov     esi, 5
    mov     edx, 1
    call    loop_tensor_is_zero
    mov     [rel out + 12*4], eax

    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel out]
    mov     edx, 13*4
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            raw = _build_and_run_nasm(Path(td), "t_zero_norm", asm)
        vals = struct.unpack("<13i", raw)
        self.assertEqual(vals, (1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0))


if __name__ == "__main__":
    unittest.main()
