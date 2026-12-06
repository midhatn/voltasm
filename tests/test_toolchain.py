"""CPU tests. Set NVDISASM to a CUDA 12+ executable for independent decode."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLCHAIN_DIR = Path(__file__).resolve().parent.parent / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

from codec import Control, assemble, instructions
from hazards import audit
from images import Image, read_image
from isa import FORMS
from sass import differential


def findings(source, arch="SM86"):
    return {f.code for f in audit(list(instructions(assemble(source, arch=arch), arch=arch)))}


class CodecTests(unittest.TestCase):
    def test_independent_machine_words(self):
        # Low and high words from NVIDIA's printed hex, including controls.
        for op, lo, hi in [
            ("S2R R0, SR_TID.X | wr=0 stall=4", 0x7919, 0x000e280000002100),
            ("IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=1",
             0x00005800ff027624, 0x000fe200078e00ff),
            ("@P0 BRA 0x60 | stall=5", 0x0000005000000947, 0x000fea0003800000),
            ("BRA 0x0 | stall=0 yield=1", 0xfffffff000007947, 0x000fc0000383ffff),
            ("IDP.4A.S8.S8 R7, R0, R5, R4 | stall=1", 0x0000000500077226, 0x000fe20000000604),
        ]:
            with self.subTest(op=op):
                binary = lo.to_bytes(8,"little") + hi.to_bytes(8,"little")
                self.assertEqual(assemble(op), binary)
                self.assertEqual(assemble(next(instructions(binary)).text()), binary)

    def test_labels_forward_and_backward(self):
        code = assemble("head: @!P2 BRA tail\nBRA head\ntail: EXIT")
        forward, back, _ = instructions(code)
        self.assertEqual((forward.guard, forward.branch_target(), back.branch_target()), (10,32,0))
        self.assertEqual(code, assemble("\n".join(i.text() for i in instructions(code))))

    def test_float_bit_patterns(self):
        for bits in ("0x80000000", "0x7fc00123", "0xff800000"):
            s = f"FMUL R2, R3, {bits}"
            code = assemble(s)
            self.assertIn(bits, next(instructions(code)).text())
        self.assertEqual(assemble("FMUL R2, R3, -0.0"), assemble("FMUL R2, R3, 0x80000000"))

    def test_memory_offsets_and_bundles(self):
        for source in ["LDG.E.128 R8, [R2.64-0x100]", "STS.64 [R0], R10",
                       "LDS R15, [0x4]", "IMMA.16832.S8.S8 R12, R8.ROW, R2.COL, RZ"]:
            code = assemble(source)
            self.assertEqual(assemble(next(instructions(code)).text()), code)
        self.assertIn("register-bundle", findings("LDG.E.128 R1, [R2.64] | wr=1"))

    def test_ada_fp8_architecture_gate(self):
        # ptxas 12.8 sm_89 m16n8k32 FP32 accumulator.
        word = 0x004fde000000ec0c << 64 | 0x000000080404727a
        raw = word.to_bytes(16, "little")
        op, = instructions(raw, arch="SM89")
        self.assertEqual(op.form.name, "QMMA.16832.F32.E5M2.E5M2")
        self.assertEqual(assemble(op.text(), arch="SM89"), raw)
        with self.assertRaises(ValueError):
            assemble(op.text(), arch="SM86")
        with self.assertRaises(ValueError):
            list(instructions(raw, arch="SM86"))

    def test_control_roundtrip(self):
        for value in [Control(), Control(15,1,0,5,63,15), Control(0,0,7,7,0,0)]:
            self.assertEqual(Control.decode(value.word()), value)
            self.assertEqual(Control.parse(str(value)), value)

    def test_reject_bad_inputs(self):
        for source in ["NOP | stall=16", "NOP | wait=64", "NOP | wr=-1", "NOP | nope=1",
                       "NOP | yield=0 yield=1", "X: NOP\nX: EXIT", "BRA nowhere",
                       "BRA 3", "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x11]",
                       "MOV R256, R0", "LDG.E R2, [R2.64+0x800000]",
                       "FMUL R2, R7, 0x100000000", "@P2 NOP", "MAGIC R1"]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                assemble(source)
        for bad in [b"\0", bytes(16), bytes([255])*16]:
            with self.assertRaises(ValueError):
                list(instructions(bad))

    def test_cli_roundtrip(self):
        cli = TOOLCHAIN_DIR / "sass.py"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.sass"
            out = Path(tmp) / "demo.bin"
            src.write_text("MOV R2, R3\nEXIT")
            subprocess.run([sys.executable, "-B", cli, "asm", src, "-o", out], check=True)
            dis = subprocess.check_output([sys.executable, "-B", cli, "dis", out], text=True)
            self.assertEqual(assemble(dis), out.read_bytes())

    @unittest.skipUnless(os.environ.get("NVDISASM"), "set NVDISASM for CUDA differential")
    def test_nvidia_every_form(self):
        # Encode all forms with distinct legal operands. NVIDIA must decode each
        # and its operand text must independently reproduce every instruction bit.
        values = dict(D="R16", A="R24", B="R32", C="R40", P="P1", Q="P2", S="SR_TID.Z",
                      I="0x35", F="-3.5", H="0x2104", L="0xea", N="0x4", O="0x40",
                      K="0x160", J="0x8", T="start")
        for arch in ("SM70","SM86","SM89"):
            with self.subTest(arch=arch):
                ops = [f.name + " " + f.template.format(**values)
                       for forms in FORMS.values() for f in forms if arch in f.arches]
                code = assemble("start: " + "\n".join(ops), arch=arch)
                image = Image(Path("forms.bin"), code, [(0,"forms")], True)
                differential(image, arch, os.environ["NVDISASM"])



    def test_volta_sm70_architecture_gate(self):
        # ptxas 12.9 sm_70 Volta Tensor Core HMMA.884 + NVLink strong system ops.
        src = "\n".join([
            "HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64 | stall=1",
            "LDG.E.STRONG.SYS R9, [R4] | wr=0 stall=4",
            "STG.E.STRONG.SYS [R2], R8 | stall=6",
            "MEMBAR.ALL.SYS | stall=6",
            "ERRBAR | stall=6",
            "CCTL.IVALL | stall=6",
            "F2F.F16.F32 R28, R28 | wr=0 stall=1",
            "F2I.TRUNC.NTZ R19, R30 | wr=0 stall=1",
            "CS2R R20, SR_GLOBALTIMERLO | wr=0 stall=1",
            "STG.E.128.STRONG.SYS [R2], R8 | rd=1 stall=6",
            "I2F.F64.U32 R4, R0 | wr=0 stall=4",
            "DMUL R6, R4, R8 | wr=1 stall=9",
            "FRND.F64 R10, R6 | wr=2 wait=2 stall=4",
            "DADD R12, R6, -R10 | wr=3 wait=4 stall=9",
            "DFMA R14, R12, R8, R4 | wr=4 wait=8 stall=9",
            "F2F.F32.F64 R16, R14 | wr=5 wait=16 stall=4",
        ])
        code = assemble(src, arch="SM70")
        text = "\n".join(i.text("SM70") for i in instructions(code, arch="SM70"))
        self.assertEqual(assemble(text, arch="SM70"), code)
        with self.assertRaises(ValueError):
            assemble("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64", arch="SM86")
        with self.assertRaises(ValueError):
            assemble("IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ", arch="SM70")

    def test_arch_mismatch_error_message(self):
        # Mnemonics defined only on another architecture report a targeted arch error.
        with self.assertRaisesRegex(ValueError, r"LDSM\.16\.M88\.2 is not available on SM70"):
            assemble("LDSM.16.M88.2 R0, [R2]", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"IMMA\.16832\.S8\.S8 is not available on SM70"):
            assemble("IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"HMMA\.884\.F32\.F32\.STEP0 is not available on SM86"):
            assemble("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64", arch="SM86")
        # Completely unknown mnemonics and bad operand syntax keep the generic message.
        with self.assertRaisesRegex(ValueError, r"unknown instruction or operand form"):
            assemble("MAGIC R1", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"unknown instruction or operand form"):
            assemble("IADD3 R0, R1", arch="SM70")

    def test_read_image_deduplicates_aliased_k_symbols(self):
        import shutil
        if not (shutil.which("nasm") and shutil.which("nm") and shutil.which("objcopy")):
            self.skipTest("requires nasm, nm, and objcopy")
        exit_word = assemble("EXIT", arch="SM70")
        lo = int.from_bytes(exit_word[:8], "little")
        hi = int.from_bytes(exit_word[8:], "little")
        asm = (
            "bits 64\n"
            "section .rodata\n"
            "align 16\n"
            "global sass_kernels_start, sass_kernels_end\n"
            "global k_alpha, k_alpha_alias, k_beta\n"
            "sass_kernels_start:\n"
            "k_alpha:\n"
            "k_alpha_alias:\n"
            f"    dq 0x{lo:016x}, 0x{hi:016x}\n"
            "k_beta:\n"
            f"    dq 0x{lo:016x}, 0x{hi:016x}\n"
            "sass_kernels_end:\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "alias.asm"
            obj = Path(tmp) / "alias.o"
            src.write_text(asm, encoding="utf-8")
            subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(obj), str(src)], check=True)
            img = read_image(obj)
            self.assertEqual([off for off, _ in img.entries], [0, 16])
            self.assertEqual(len(img.entries), 2)
            self.assertEqual(img.entries[1][1], "k_beta")


class AuditTests(unittest.TestCase):
    def test_explicit_wait_fixes_xu_reuse(self):
        start = "MUFU.EX2 R3, R2 | wr=0\n"
        self.assertIn("xu-barrier-reuse", findings(start + "MUFU.RCP R7, R8 | wr=0"))
        self.assertFalse(findings(start + "MUFU.RCP R7, R3 | wr=0 wait=1\nEXIT | wait=1"))

    def test_cfg_merge_and_backedge(self):
        body = "@P0 BRA join\nMUFU.RSQ R8, R4 | wr=1\njoin: MUFU.RSQ R9, R3 | wr=1"
        self.assertIn("xu-barrier-reuse", findings(body))
        self.assertIn("xu-barrier-reuse", findings("loop: F2I.NTZ R3, R2 | wr=1\nBRA loop"))
        self.assertNotIn("xu-barrier-reuse", findings(body.replace("join: MUFU","join: NOP | wait=2\nMUFU")))

    def test_lsu_raw_war(self):
        self.assertIn("scoreboard-RAW", findings("LDG.E.128 R8, [R4.64] | wr=2\nMOV R16, R11"))
        self.assertIn("scoreboard-WAR", findings("STG.E [R4.64], R8 | rd=1\nMOV R5, RZ"))
        self.assertFalse(findings("LDG.E R8, [R4.64] | wr=2\nMOV R10, R8 | wait=4"))

    def test_volta_sm70_wide_lsu_and_hmma_hazards(self):
        # SM70 global loads/stores carry .SYS after .64/.128; upper bundle regs and alignment must still be checked.
        self.assertIn("scoreboard-RAW", findings("LDG.E.128.SYS R8, [R4] | wr=2\nMOV R16, R11", arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("LDG.E.128.STRONG.SYS R8, [R4] | wr=2\nMOV R16, R11", arch="SM70"))
        self.assertIn("scoreboard-WAR", findings("STG.E.64.SYS [R4], R8 | rd=1\nMOV R9, RZ", arch="SM70"))
        self.assertIn("register-bundle", findings("LDG.E.128.SYS R10, [R4] | wr=2", arch="SM70"))
        self.assertIn("register-bundle", findings("STG.E.64.SYS [R4], R9 | rd=1", arch="SM70"))
        self.assertIn("tensor-latency", findings("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64\nMOV R8, R65", arch="SM70"))

    def test_tensor_latency_and_bank(self):
        for op in ("HMMA.16816.F32 R16, R8, R4, RZ",
                   "IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ"):
            self.assertIn("tensor-latency", findings(op + "\nMOV R8, R17"))
            self.assertNotIn("tensor-latency", findings(op + " | stall=12 yield=1\n"
                                                       "NOP | stall=12 yield=1\nMOV R8, R17"))
        self.assertIn("register-bank", findings("FFMA R2, R4, R6, R8"))
        self.assertNotIn("register-bank", findings("FFMA R2, R4, R5, R8"))

    def test_reserved_and_control_flow(self):
        self.assertEqual(findings("NOP | stall=12 rd=6"), {"stall-yield","barrier-index"})
        self.assertIn("branch-target", findings("BRA 0x100"))
        self.assertEqual(findings("EXIT\nMUFU.EX2 R2, R3 | wr=0\nMUFU.RCP R4, R5 | wr=0"), set())


if __name__ == "__main__":
    unittest.main()
