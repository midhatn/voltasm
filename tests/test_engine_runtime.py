"""Runtime tests for PR #111 BPE tokenizer non-truncation, full-kernel static
round-trip/audit, and ./voltasm pure static ELF + CLI invariants."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70
import check_raw_sm70
import codec
import images
import hazards


PR111_HARNESS_ASM = r"""
bits 64
default rel

%include "constants.inc"

extern tok_encode_bpe
extern g_tok_pretok
extern sys_exit_group

global _start
global g_ctx

section .bss
alignb 64
g_ctx:      resb 512
b2t_tbl:    resd 256
ht_tbl:     resb (MODEL_HT_MASK + 1) * 16
in_buf:     resb 12000
out_buf:    resd 4097

section .text

; insert_merge(rdi = tok_a, rsi = tok_b, edx = merged_id, ecx = rank)
insert_merge:
    mov     rax, rdi
    shl     rax, 32
    or      rax, rsi                    ; key = (a << 32) | b
    mov     r8, rax
    mov     r9, FIB_MULT_64
    imul    r8, r9
    shr     r8, HT_SHIFT                ; slot
    lea     r10, [rel ht_tbl]
    mov     r11, MODEL_HT_MASK
.probe:
    mov     r9, r8
    shl     r9, 4
    cmp     dword [r10 + r9 + HT_RANK], HT_EMPTY_RANK
    je      .store
    inc     r8
    and     r8, r11
    jmp     .probe
.store:
    mov     [r10 + r9 + HT_KEY], rax
    mov     [r10 + r9 + HT_MERGED], edx
    mov     [r10 + r9 + HT_RANK], ecx
    ret

_start:
    ; 1. Initialize byte_to_tok[i] = i
    lea     rdi, [rel b2t_tbl]
    xor     ecx, ecx
.init_b2t:
    mov     [rdi + rcx*4], ecx
    inc     ecx
    cmp     ecx, 256
    jb      .init_b2t

    ; 2. Initialize all 524,288 merge hash table ranks to HT_EMPTY_RANK
    lea     rdi, [rel ht_tbl]
    mov     rcx, MODEL_HT_MASK + 1
    mov     eax, HT_EMPTY_RANK
.init_ht:
    mov     [rdi + HT_RANK], eax
    add     rdi, 16
    dec     rcx
    jnz     .init_ht

    ; 3. Insert 3 BPE merges: 'a'+'b'->256 (rank 0), 'c'+'d'->257 (rank 1), 256+257->258 (rank 2)
    mov     edi, 'a'
    mov     esi, 'b'
    mov     edx, 256
    xor     ecx, ecx
    call    insert_merge

    mov     edi, 'c'
    mov     esi, 'd'
    mov     edx, 257
    mov     ecx, 1
    call    insert_merge

    mov     edi, 256
    mov     esi, 257
    mov     edx, 258
    mov     ecx, 2
    call    insert_merge

    ; 4. Populate g_ctx tokenizer pointers
    lea     rax, [rel g_ctx]
    lea     rcx, [rel b2t_tbl]
    mov     [rax + CTX_B2T_PTR], rcx
    lea     rcx, [rel ht_tbl]
    mov     [rax + CTX_HT_PTR], rcx
    mov     qword [rax + CTX_HT_MASK], MODEL_HT_MASK
    mov     qword [rel g_tok_pretok], 0

    ; 5. Fill 12,000-byte input with 3,000 copies of "abcd"
    lea     rdi, [rel in_buf]
    mov     ecx, 3000
    mov     eax, 0x64636261             ; "abcd" little-endian
.fill_in:
    mov     [rdi], eax
    add     rdi, 4
    dec     ecx
    jnz     .fill_in

    ; Case A (PR #111 regression): len=12000 > max_toks=4096 must NOT truncate input
    ; bytes before merging; must return exact 3,000 merged tokens (all == 258).
    lea     rdi, [rel in_buf]
    mov     rsi, 12000
    lea     rdx, [rel out_buf]
    mov     rcx, 4096
    call    tok_encode_bpe
    cmp     rax, 3000
    jne     .fail_a_len

    lea     rdi, [rel out_buf]
    mov     ecx, 3000
.chk_a:
    cmp     dword [rdi], 258
    jne     .fail_a_tok
    add     rdi, 4
    dec     ecx
    jnz     .chk_a

    ; Case B (clamp + overflow canary): len=12000 (3000 merged tokens), max_toks=2000
    ; Must return 2,000 tokens (all == 258) and leave canary at out_buf[2000] untouched.
    lea     rdi, [rel out_buf]
    mov     dword [rdi + 2000*4], 0xDEADBEEF
    lea     rdi, [rel in_buf]
    mov     rsi, 12000
    lea     rdx, [rel out_buf]
    mov     rcx, 2000
    call    tok_encode_bpe
    cmp     rax, 2000
    jne     .fail_b_len

    lea     rdi, [rel out_buf]
    cmp     dword [rdi + 2000*4], 0xDEADBEEF
    jne     .fail_b_canary
    mov     ecx, 2000
.chk_b:
    cmp     dword [rdi], 258
    jne     .fail_b_tok
    add     rdi, 4
    dec     ecx
    jnz     .chk_b

    ; Case C (edge cases): len=0 and max_toks=0 both return 0 safely.
    lea     rdi, [rel in_buf]
    xor     esi, esi
    lea     rdx, [rel out_buf]
    mov     rcx, 4096
    call    tok_encode_bpe
    test    rax, rax
    jnz     .fail_c_empty

    lea     rdi, [rel in_buf]
    mov     rsi, 12000
    lea     rdx, [rel out_buf]
    xor     ecx, ecx
    call    tok_encode_bpe
    test    rax, rax
    jnz     .fail_c_zero_cap

    xor     edi, edi
    call    sys_exit_group

.fail_a_len:    mov edi, 10
                call sys_exit_group
.fail_a_tok:    mov edi, 11
                call sys_exit_group
.fail_b_len:    mov edi, 12
                call sys_exit_group
.fail_b_canary: mov edi, 13
                call sys_exit_group
.fail_b_tok:    mov edi, 14
                call sys_exit_group
.fail_c_empty:  mov edi, 15
                call sys_exit_group
.fail_c_zero_cap:
                mov edi, 16
                call sys_exit_group
"""


class PR111TokenizerTruncationTests(unittest.TestCase):
    """Verify PR #111 BPE tokenizer fix (12,000 B -> 3,000 tokens, no premature truncation)."""

    def test_max_prompt_tokens_256k_constant(self):
        consts = (REPO_ROOT / "engine/runtime/constants.inc").read_text(encoding="utf-8")
        m = re.search(r"^\s*%define\s+MAX_PROMPT_TOKENS\s+(\d+)\b", consts, re.M)
        self.assertIsNotNone(m, "MAX_PROMPT_TOKENS missing from engine/runtime/constants.inc")
        self.assertEqual(int(m.group(1)), 262144)

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld"),
        "requires nasm and ld",
    )
    def test_tok_bpe_piece_12000_bytes_to_3000_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            harness_asm = tdp / "test_pr111.asm"
            harness_o = tdp / "test_pr111.o"
            tok_o = tdp / "tokenizer.o"
            sys_o = tdp / "syscalls.o"
            pre_o = tdp / "pretok.o"
            exe = tdp / "test_pr111"
            harness_asm.write_text(PR111_HARNESS_ASM, encoding="utf-8")

            nasm_base = ["nasm", "-Werror", "-f", "elf64", f"-I{REPO_ROOT / 'engine/runtime'}"]
            subprocess.run(nasm_base + ["-o", str(harness_o), str(harness_asm)], check=True)
            subprocess.run(nasm_base + ["-o", str(tok_o), str(REPO_ROOT / "engine/runtime/tokenizer.asm")], check=True)
            subprocess.run(nasm_base + ["-o", str(sys_o), str(REPO_ROOT / "engine/runtime/syscalls.asm")], check=True)
            subprocess.run(nasm_base + ["-o", str(pre_o), str(REPO_ROOT / "engine/runtime/pretok.asm")], check=True)
            subprocess.run(
                ["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe),
                 str(harness_o), str(tok_o), str(sys_o), str(pre_o)],
                check=True,
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(
                res.returncode,
                0,
                f"PR #111 tokenizer harness failed with exit code {res.returncode} "
                f"(10=bad len on 12000B->3000tok, 11=bad tok, 12=clamp len, 13=overflow canary, "
                f"14=clamp tok, 15=empty, 16=zero_cap)",
            )


class VoltasmBinaryAndKernelAuditTests(unittest.TestCase):
    """Verify ./voltasm static ELF invariants, CLI --help, and full-kernel SM70 audit."""

    @unittest.skipUnless(
        (REPO_ROOT / "voltasm").is_file() and shutil.which("file") and shutil.which("readelf"),
        "requires built ./voltasm, file, and readelf",
    )
    def test_voltasm_static_elf_no_libc_and_cli_help(self):
        exe = REPO_ROOT / "voltasm"
        v = subprocess.run(
            ["bash", str(REPO_ROOT / "tests/verify_static_elf.sh"), str(exe)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(v.returncode, 0, v.stderr)
        self.assertIn("0 INTERP, 0 DYNAMIC, GNU_STACK RW, stripped", v.stdout)

        r_help = subprocess.run([str(exe), "--help"], capture_output=True, text=True)
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertTrue(r_help.stdout.startswith("Usage: voltasm "), r_help.stdout)

        r_h = subprocess.run([str(exe), "-h"], capture_output=True, text=True)
        self.assertEqual(r_h.returncode, 0, r_h.stderr)
        self.assertTrue(r_h.stdout.startswith("Usage: voltasm "), r_h.stdout)

        r_empty = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(r_empty.returncode, 1)
        self.assertTrue(r_empty.stdout.startswith("Usage: voltasm "), r_empty.stdout)

        # --help after another flag exits 0; -p consumes "--help" as prompt text (missing model -> rc=1)
        r_after = subprocess.run([str(exe), "-m", "fake_model", "--help"], capture_output=True, text=True)
        self.assertEqual(r_after.returncode, 0, r_after.stderr)
        self.assertTrue(r_after.stdout.startswith("Usage: voltasm "), r_after.stdout)

        r_prompt_help = subprocess.run([str(exe), "-p", "--help"], capture_output=True, text=True)
        self.assertEqual(r_prompt_help.returncode, 1)
        self.assertTrue(r_prompt_help.stdout.startswith("Usage: voltasm "), r_prompt_help.stdout)

        # Bounds and enum validation fail closed with Usage (rc=1)
        for bad_args in (["-m", "fake", "--max-seq", "511"], ["-m", "fake", "--max-seq", "262145"], ["-m", "fake", "--frspec", "128k"]):
            r_bad = subprocess.run([str(exe), *bad_args], capture_output=True, text=True)
            self.assertEqual(r_bad.returncode, 1, f"expected rc=1 for {bad_args}")
            self.assertTrue(r_bad.stdout.startswith("Usage: voltasm "), r_bad.stdout)

        prof = REPO_ROOT / "build/voltasm-prof"
        if prof.is_file():
            r_prof = subprocess.run([str(prof), "--help"], capture_output=True, text=True)
            self.assertEqual(r_prof.returncode, 0, r_prof.stderr)
            self.assertTrue(r_prof.stdout.startswith("Usage: voltasm "), r_prof.stdout)

    @unittest.skipUnless(
        (REPO_ROOT / "build/kernels_all_q38.o").is_file()
        and (REPO_ROOT / "voltasm").is_file()
        and shutil.which("nm")
        and shutil.which("objcopy"),
        "requires built build/kernels_all_q38.o, ./voltasm, nm, and objcopy",
    )
    def test_kernels_static_audit_and_rodata_integrity(self):
        obj = REPO_ROOT / "build/kernels_all_q38.o"
        exe = REPO_ROOT / "voltasm"
        entries = audit_sass_sm70.kernel_entries(obj)
        self.assertEqual(len(entries), 238)

        with tempfile.TemporaryDirectory() as td:
            ro = Path(td) / "ro.bin"
            subprocess.check_call(["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(ro)])
            raw = ro.read_bytes()
        self.assertEqual(len(raw), 2734848)
        self.assertEqual(len(raw) // 16, 170928)

        n_k, n_s, n_b, backend = audit_sass_sm70.audit_blob(raw, entries, disasm_mode="builtin")
        self.assertEqual((n_k, n_s, n_b, backend), (238, 170928, 2734848, "builtin"))

        # Confirm ./voltasm contains exact audited .rodata once
        audit_sass_sm70.audit(obj, exe, disasm_mode="builtin")

        n_checked, hard_errs, mio_war_errs = check_raw_sm70.audit_object(obj, disasm_mode="builtin")
        self.assertEqual((n_checked, hard_errs, mio_war_errs), (238, 0, 0))

        # Full 128-bit SM70 round-trip + CFG scoreboard check via toolchain/codec.py & hazards.py
        img = images.read_image(obj)
        self.assertEqual(len(img.entries), 238)
        ends = [off for off, _ in img.entries[1:]] + [len(img.data)]
        total_slots = 0
        for (off, _), end in zip(img.entries, ends):
            chunk = img.data[off:end]
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            total_slots += len(insns)
            text = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=off), chunk)
            errs = [f for f in hazards.audit(insns) if f.severity == "error"]
            self.assertEqual(errs, [])
        self.assertEqual(total_slots, 170928)


if __name__ == "__main__":
    unittest.main()
