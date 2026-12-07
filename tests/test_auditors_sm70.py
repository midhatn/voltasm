"""Synthetic positive and negative tests proving both SM70 static auditors catch
real Volta hardware hazards under --disasm builtin (zero CUDA required) and fail
closed when --disasm nvdisasm is requested without nvdisasm present."""
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

from codec import assemble
import audit_sass_sm70
import check_raw_sm70


def build_minimal_rodata_elf(kernels):
    """Build a valid ELF64 relocatable object containing .rodata and global k_* symbols.

    Args:
        kernels: list of (name, raw_bytes) pairs (each raw_bytes 16-byte aligned).
    """
    rodata = bytearray()
    sym_defs = []
    for name, payload in kernels:
        assert len(payload) % 16 == 0, f"{name} length not 16-byte aligned"
        sym_defs.append((name, len(rodata), len(payload)))
        rodata.extend(payload)
    sym_defs.append(("sass_kernels_end", len(rodata), 0))

    strtab = bytearray(b"\x00")
    symtab = bytearray(24)  # STN_UNDEF
    for name, off, size in sym_defs:
        name_off = len(strtab)
        strtab.extend(name.encode("ascii") + b"\x00")
        st_info = (1 << 4) | 1  # STB_GLOBAL | STT_OBJECT
        symtab.extend(struct.pack("<IBBHQQ", name_off, st_info, 0, 1, off, size))

    shstrtab = b"\x00.rodata\x00.strtab\x00.symtab\x00.shstrtab\x00"

    def align(buf, n):
        rem = len(buf) % n
        if rem:
            buf.extend(b"\x00" * (n - rem))

    body = bytearray(64)  # reserve ELF64 header
    align(body, 16)
    ro_off = len(body)
    body.extend(rodata)

    str_off = len(body)
    body.extend(strtab)

    align(body, 8)
    sym_off = len(body)
    body.extend(symtab)

    shstr_off = len(body)
    body.extend(shstrtab)

    align(body, 8)
    shoff = len(body)

    # Section header entries: NULL, .rodata, .strtab, .symtab, .shstrtab
    shdrs = bytearray()
    shdrs.extend(struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    shdrs.extend(struct.pack("<IIQQQQIIQQ", 1, 1, 0x2, 0, ro_off, len(rodata), 0, 0, 16, 0))
    shdrs.extend(struct.pack("<IIQQQQIIQQ", 9, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0))
    shdrs.extend(struct.pack("<IIQQQQIIQQ", 17, 2, 0, 0, sym_off, len(symtab), 2, 1, 8, 24))
    shdrs.extend(struct.pack("<IIQQQQIIQQ", 25, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0))
    body.extend(shdrs)

    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        1,       # ET_REL
        62,      # EM_X86_64
        1,       # EV_CURRENT
        0,       # e_entry
        0,       # e_phoff
        shoff,   # e_shoff
        0,       # e_flags
        64,      # e_ehsize
        0,       # e_phentsize
        0,       # e_phnum
        64,      # e_shentsize
        5,       # e_shnum
        4,       # e_shstrndx
    )
    body[0:64] = ehdr
    return bytes(body)


def sm70(src):
    return assemble(src, arch="SM70")


class AuditSassSm70BuiltinTests(unittest.TestCase):
    """Direct and CLI negative/positive tests for toolchain/audit_sass_sm70.py."""

    def _audit(self, src, name="k_synth"):
        raw = sm70(src)
        return audit_sass_sm70.audit_blob(raw, [(0, name)], disasm_mode="builtin")

    def test_clean_kernel_passes(self):
        src = "\n".join([
            "HADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | stall=8",
            "IADD3 R6, R2, R3, RZ | stall=5",
            "FADD R10, R8, R6 | stall=4",
            "IMAD.WIDE.U32 R12, R0, 0x10, R14 | stall=6",
            "LDG.E.SYS R16, [R12] | wr=0 stall=4",
            "MUFU.EX2 R18, R10 | wr=1 stall=4",
            "MUFU.RCP R20, R18 | wr=1 wait=2 stall=4",
            "NOP | stall=12 yield=1",
            "EXIT | wait=3 stall=5",
        ])
        n_k, n_s, n_b, backend = self._audit(src)
        self.assertEqual((n_k, n_s, n_b, backend), (1, 9, 144, "builtin"))

    def test_rejects_illegal_opcode(self):
        bad = bytes(16) + sm70("EXIT | stall=5")
        with self.assertRaisesRegex(ValueError, "illegal SM70 opcode"):
            audit_sass_sm70.audit_blob(bad, [(0, "k_bad_op")], disasm_mode="builtin")

    def test_rejects_illegal_stall_yield(self):
        src = "NOP | stall=12 yield=0\nEXIT | stall=5"
        with self.assertRaisesRegex(ValueError, "illegal stall/yield"):
            self._audit(src)
        # stall=12 with yield=1 must pass
        self._audit("NOP | stall=12 yield=1\nEXIT | stall=5")

    def test_rejects_hadd2_f32_under_8c(self):
        bad = "HADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | stall=7\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5"
        with self.assertRaisesRegex(ValueError, r"HADD2\.F32 <8c latency hazard"):
            self._audit(bad)
        ok = bad.replace("stall=7", "stall=8")
        self._audit(ok)

    def test_rejects_iadd3_to_fp32_under_5c(self):
        bad = "IADD3 R8, R4, R5, RZ | stall=4\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5"
        with self.assertRaisesRegex(ValueError, "IADD3->FP32 <5c latency hazard"):
            self._audit(bad)
        ok = bad.replace("stall=4\nFADD", "stall=5\nFADD")
        self._audit(ok)

    def test_rejects_imad_wide_to_ldg_and_stg_under_4c(self):
        bad_ldg = "IMAD.WIDE.U32 R4, R0, R1, R2 | stall=3\nLDG.E.SYS R8, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5"
        with self.assertRaisesRegex(ValueError, r"IMAD\.WIDE->LDG/STG <4c latency hazard"):
            self._audit(bad_ldg)
        bad_stg = "IMAD.WIDE.U32 R4, R0, R1, R2 | stall=2\nSTG.E.SYS [R4], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"
        with self.assertRaisesRegex(ValueError, r"IMAD\.WIDE->LDG/STG <4c latency hazard"):
            self._audit(bad_stg)
        self._audit(bad_ldg.replace("stall=3", "stall=4"))
        self._audit(bad_stg.replace("stall=2", "stall=4"))

    def test_rejects_xu_barrier_reuse_straight_and_loop(self):
        bad_straight = "MUFU.EX2 R8, R4 | wr=1 stall=4\nMUFU.RCP R10, R6 | wr=1 stall=4\nEXIT | wait=2 stall=5"
        with self.assertRaisesRegex(ValueError, "XU write-barrier reuses"):
            self._audit(bad_straight)
        bad_loop = "loop: F2F.F16.F32 R8, R4 | wr=2 stall=4\n@P0 BRA loop | stall=5\nEXIT | wait=4 stall=5"
        with self.assertRaisesRegex(ValueError, "XU write-barrier reuses"):
            self._audit(bad_loop)
        ok = "MUFU.EX2 R8, R4 | wr=1 stall=4\nMUFU.RCP R10, R6 | wr=1 wait=2 stall=4\nEXIT | wait=2 stall=5"
        self._audit(ok)

    def test_rejects_xu_fp64_and_popc_barrier_reuse(self):
        cases = [
            ("FRND.F64", "FRND.F64 R8, R4 | wr=0 stall=4"),
            ("DMUL", "DMUL R8, R4, R6 | wr=0 stall=4"),
            ("DADD", "DADD R8, R4, -R6 | wr=0 stall=4"),
            ("DFMA", "DFMA R8, R4, R6, R2 | wr=0 stall=4"),
            ("POPC", "POPC R8, R4 | wr=0 stall=4"),
        ]
        for label, first in cases:
            with self.subTest(op=label):
                bad = f"{first}\nIADD3 R10, R2, R3, RZ | wr=0 stall=4\nEXIT | wait=1 stall=5"
                with self.assertRaisesRegex(ValueError, "XU write-barrier reuses"):
                    self._audit(bad)
                ok = f"{first}\nIADD3 R10, R2, R3, RZ | wr=0 wait=1 stall=4\nEXIT | wait=1 stall=5"
                self._audit(ok)

    def test_rejects_adjacent_load_half2_wait(self):
        bad_cases = [
            ("LDG->HADD2.F32 st=1", "LDG.E.SYS R4, [R2] | wr=0 stall=1\nHADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | wait=1 stall=8\nEXIT | stall=5"),
            ("LDG->HADD2.F32 st=0", "LDG.E.SYS R4, [R2] | wr=3 stall=0\nHADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | wait=8 stall=8\nEXIT | stall=5"),
            ("LDS->HADD2.F32 st=1", "LDS R4, [R2] | wr=2 stall=1\nHADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | wait=4 stall=8\nEXIT | stall=5"),
            ("LDG->HFMA2 st=1", "LDG.E.SYS R4, [R2] | wr=1 stall=1\nHFMA2 R8, R4, R6, R8 | wait=2 stall=6\nEXIT | stall=5"),
            ("LDS->HMUL2 st=0", "LDS R4, [R2] | wr=5 stall=0\nHMUL2 R8, R4, R6 | wait=32 stall=6\nEXIT | stall=5"),
        ]
        for label, bad in bad_cases:
            with self.subTest(bad=label):
                with self.assertRaisesRegex(ValueError, r"adjacent LDG/LDS\(wr<6,stall<2\)->HADD2\.F32/HFMA2/HMUL2 wait hazard"):
                    self._audit(bad)

        ok_cases = [
            ("stall=2", "LDG.E.SYS R4, [R2] | wr=0 stall=2\nHADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | wait=1 stall=8\nEXIT | stall=5"),
            ("lds stall=2", "LDS R4, [R2] | wr=2 stall=2\nHMUL2 R8, R4, R6 | wait=4 stall=6\nEXIT | stall=5"),
            ("different wait bit", "LDG.E.SYS R4, [R2] | wr=0 stall=1\nHADD2.F32 R8, R6.H0_H0, -RZ.H0_H0 | wait=2 stall=8\nEXIT | wait=1 stall=5"),
            ("dist=2 intervening nop", "LDG.E.SYS R4, [R2] | wr=0 stall=1\nNOP | stall=1\nHFMA2 R8, R4, R6, R8 | wait=1 stall=6\nEXIT | stall=5"),
            ("non-half2 consumer", "LDG.E.SYS R4, [R2] | wr=0 stall=1\nFADD R8, R4, R6 | wait=1 stall=6\nEXIT | stall=5"),
        ]
        for label, ok in ok_cases:
            with self.subTest(ok=label):
                self._audit(ok)


class CheckRawSm70BuiltinTests(unittest.TestCase):
    """Direct negative/positive tests for toolchain/check_raw_sm70.py."""

    def _check(self, src):
        chunk = sm70(src)
        dis = check_raw_sm70.disassemble_chunk(chunk, backend="builtin")
        return check_raw_sm70.analyze_kernel(chunk, dis)

    def test_same_pipe_alu_raw_under_4c(self):
        errs, wars = self._check("IADD3 R8, R4, R5, RZ | stall=3\nIADD3 R10, R8, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertTrue(errs)
        self.assertFalse(wars)
        errs_ok, _ = self._check("IADD3 R8, R4, R5, RZ | stall=4\nIADD3 R10, R8, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertFalse(errs_ok)

    def test_cross_pipe_int_to_imad_under_6c(self):
        errs, _ = self._check("IADD3 R8, R4, R5, RZ | stall=5\nIMAD.U32 R10, R8, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("IADD3 R8, R4, R5, RZ | stall=6\nIMAD.U32 R10, R8, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertFalse(errs_ok)

    def test_cross_pipe_int_to_fp16x2_under_6c(self):
        errs, _ = self._check("LOP3.LUT R8, R4, R5, RZ, 0xc0, !PT | stall=5\nHFMA2 R10, R8, R2, R3 | stall=4\nEXIT | stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("LOP3.LUT R8, R4, R5, RZ, 0xc0, !PT | stall=6\nHFMA2 R10, R8, R2, R3 | stall=4\nEXIT | stall=5")
        self.assertFalse(errs_ok)

    def test_imad_to_mio_addr_under_6c(self):
        errs, _ = self._check("IMAD.WIDE.U32 R4, R0, R1, R2 | stall=5\nLDG.E.128.SYS R8, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("IMAD.WIDE.U32 R4, R0, R1, R2 | stall=6\nLDG.E.128.SYS R8, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5")
        self.assertFalse(errs_ok)

    def test_fp64_under_9c(self):
        errs, _ = self._check("DMUL R8, R4, R6 | stall=8\nDADD R10, R8, -R4 | stall=9\nEXIT | stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("DMUL R8, R4, R6 | stall=9\nDADD R10, R8, -R4 | stall=9\nEXIT | stall=5")
        self.assertFalse(errs_ok)
        # Also verify upper register (R9) of 2-register FP64 output is tracked at <9c
        errs_hi, _ = self._check("DMUL R8, R4, R6 | stall=8\nIADD3 R12, R9, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertTrue(errs_hi)
        errs_hi_ok, _ = self._check("DMUL R8, R4, R6 | stall=9\nIADD3 R12, R9, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertFalse(errs_hi_ok)

    def test_mio_stg_128_strong_sys_war(self):
        bad_data = "STG.E.128.STRONG.SYS [R4], R8 | rd=1 stall=6\nIADD3 R11, R11, 0x1, RZ | stall=4\nEXIT | wait=2 stall=5"
        errs, wars = self._check(bad_data)
        self.assertFalse(errs)
        self.assertTrue(wars)
        bad_addr = "STG.E.128.STRONG.SYS [R4], R8 | rd=1 stall=6\nIADD3 R5, R5, 0x1, RZ | stall=4\nEXIT | wait=2 stall=5"
        errs_a, wars_a = self._check(bad_addr)
        self.assertFalse(errs_a)
        self.assertTrue(wars_a)
        ok = bad_data.replace("IADD3 R11, R11, 0x1, RZ | stall=4", "IADD3 R11, R11, 0x1, RZ | wait=2 stall=4")
        _, wars_ok = self._check(ok)
        self.assertFalse(wars_ok)

    def test_hadd2_f32_under_9c(self):
        errs, _ = self._check("HADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | stall=8\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("HADD2.F32 R8, R4.H0_H0, -RZ.H0_H0 | stall=9\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5")
        self.assertFalse(errs_ok)

    def test_predicate_latency_bra_and_sel(self):
        errs_bra, _ = self._check(
            "ISETP.LT.U32.AND P0, PT, R4, R5, PT | stall=11\n@P0 BRA done | stall=5\ndone: EXIT | stall=5"
        )
        self.assertTrue(errs_bra)
        errs_bra_ok, _ = self._check(
            "ISETP.LT.U32.AND P0, PT, R4, R5, PT | stall=12 yield=1\n@P0 BRA done | stall=5\ndone: EXIT | stall=5"
        )
        self.assertFalse(errs_bra_ok)
        errs_sel, _ = self._check(
            "ISETP.LT.U32.AND P0, PT, R4, R5, PT | stall=5\nSEL R8, R4, R5, P0 | stall=4\nEXIT | stall=5"
        )
        self.assertTrue(errs_sel)
        errs_sel_ok, _ = self._check(
            "ISETP.LT.U32.AND P0, PT, R4, R5, PT | stall=6\nSEL R8, R4, R5, P0 | stall=4\nEXIT | stall=5"
        )
        self.assertFalse(errs_sel_ok)

    def test_cfg_loop_backedge_raw(self):
        bad_loop = "\n".join([
            "loop: IADD3 R10, R8, R2, RZ | stall=4",
            "IADD3 R8, R4, R5, RZ | stall=2",
            "@P0 BRA loop | stall=1",
            "EXIT | stall=5",
        ])
        errs, _ = self._check(bad_loop)
        self.assertTrue(errs)

    def test_mio_ldg_addr_war_clobber_hi32(self):
        bad = "\n".join([
            "LDG.E.128.SYS R8, [R4] | wr=0 stall=6",
            "IADD3 R5, R5, 0x10, RZ | stall=4",
            "EXIT | wait=1 stall=5",
        ])
        errs, wars = self._check(bad)
        self.assertFalse(errs)
        self.assertTrue(wars)
        ok = bad.replace("IADD3 R5, R5, 0x10, RZ | stall=4", "IADD3 R5, R5, 0x10, RZ | wait=1 stall=4")
        _, wars_ok = self._check(ok)
        self.assertFalse(wars_ok)

    def test_mio_stg_src_war_clobber_upper_bundle(self):
        bad = "\n".join([
            "STG.E.128.SYS [R4], R8 | rd=1 stall=6",
            "IADD3 R11, R11, 0x1, RZ | stall=4",
            "EXIT | wait=2 stall=5",
        ])
        errs, wars = self._check(bad)
        self.assertFalse(errs)
        self.assertTrue(wars)
        ok = bad.replace("IADD3 R11, R11, 0x1, RZ | stall=4", "IADD3 R11, R11, 0x1, RZ | wait=2 stall=4")
        _, wars_ok = self._check(ok)
        self.assertFalse(wars_ok)

    def test_cross_pipe_imad_to_int_under_6c(self):
        errs, _ = self._check("IMAD.U32 R8, R4, R5, RZ | stall=5\nIADD3 R10, R8, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("IMAD.U32 R8, R4, R5, RZ | stall=6\nIADD3 R10, R8, R2, RZ | stall=4\nEXIT | stall=5")
        self.assertFalse(errs_ok)

    def test_alu_to_shfl_under_6c(self):
        errs, _ = self._check("IADD3 R8, R4, R5, RZ | stall=5\nSHFL.BFLY PT, R10, R8, 0x10, 0x1f | wr=0 stall=4\nEXIT | wait=1 stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("IADD3 R8, R4, R5, RZ | stall=6\nSHFL.BFLY PT, R10, R8, 0x10, 0x1f | wr=0 stall=4\nEXIT | wait=1 stall=5")
        self.assertFalse(errs_ok)

    def test_r2p_predicate_latency_under_12c(self):
        errs, _ = self._check("R2P PR, R4, 0x1 | stall=11\n@P0 BRA done | stall=5\ndone: EXIT | stall=5")
        self.assertTrue(errs)
        errs_ok, _ = self._check("R2P PR, R4, 0x1 | stall=12 yield=1\n@P0 BRA done | stall=5\ndone: EXIT | stall=5")
        self.assertFalse(errs_ok)

    def test_mio_lds_addr_and_sts_src_war(self):
        bad_lds = "LDS.64 R8, [R4] | wr=0 stall=6\nIADD3 R4, R4, 0x10, RZ | stall=4\nEXIT | wait=1 stall=5"
        errs, wars = self._check(bad_lds)
        self.assertFalse(errs)
        self.assertTrue(wars)
        ok_lds = bad_lds.replace("IADD3 R4, R4, 0x10, RZ | stall=4", "IADD3 R4, R4, 0x10, RZ | wait=1 stall=4")
        _, wars_ok = self._check(ok_lds)
        self.assertFalse(wars_ok)

        bad_sts = "STS.64 [R4], R8 | rd=1 stall=6\nIADD3 R9, R9, 0x1, RZ | stall=4\nEXIT | wait=2 stall=5"
        errs_s, wars_s = self._check(bad_sts)
        self.assertFalse(errs_s)
        self.assertTrue(wars_s)
        ok_sts = bad_sts.replace("IADD3 R9, R9, 0x1, RZ | stall=4", "IADD3 R9, R9, 0x1, RZ | wait=2 stall=4")
        _, wars_s_ok = self._check(ok_sts)
        self.assertFalse(wars_s_ok)

    def test_cross_pipe_fsel_fmnmx_and_fma_under_6c(self):
        # Silicon-proven GV100 law: FSEL (0x0208) and FMNMX (0x0209) execute on ALU/FCMP,
        # not FP32 FMA; FMA <-> {FSEL, FMNMX} < 6c reads stale register contents.
        pairs = [
            ("FSEL->FSUB(FADD neg)", "FSEL R8, R4, R5, P0 | stall={s}\nFADD R10, R6, -R8 | stall=4\nEXIT | stall=5"),
            ("FSEL->FMUL", "FSEL R8, R4, R5, P0 | stall={s}\nFMUL R10, R8, R2 | stall=4\nEXIT | stall=5"),
            ("FSEL->FFMA", "FSEL R8, R4, R5, P0 | stall={s}\nFFMA R10, R8, R2, R3 | stall=4\nEXIT | stall=5"),
            ("FADD->FSEL", "FADD R8, R4, R5 | stall={s}\nFSEL R10, R8, R2, P0 | stall=4\nEXIT | stall=5"),
            ("FMUL->FSEL", "FMUL R8, R4, R5 | stall={s}\nFSEL R10, R8, R2, P0 | stall=4\nEXIT | stall=5"),
            ("FMUL->FMNMX", "FMUL R8, R4, R5 | stall={s}\nFMNMX R10, R8, R2, !PT | stall=4\nEXIT | stall=5"),
            ("FADD->FMNMX", "FADD R8, R4, -R5 | stall={s}\nFMNMX R10, R2, |R8|, !PT | stall=4\nEXIT | stall=5"),
            ("FMNMX->FADD", "FMNMX R8, R4, R5, !PT | stall={s}\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5"),
            ("IMAD->FSEL", "IMAD.U32 R8, R4, R5, RZ | stall={s}\nFSEL R10, R8, R2, P0 | stall=4\nEXIT | stall=5"),
            ("FSEL->IMAD", "FSEL R8, R4, R5, P0 | stall={s}\nIMAD.U32 R10, R8, R2, RZ | stall=4\nEXIT | stall=5"),
        ]
        for label, tmpl in pairs:
            for bad_s in (4, 5):
                with self.subTest(case=label, stall=bad_s):
                    errs, _ = self._check(tmpl.format(s=bad_s))
                    self.assertTrue(errs, f"expected RAW error for {label} at stall={bad_s}")
            with self.subTest(case=label, stall=6):
                errs_ok, _ = self._check(tmpl.format(s=6))
                self.assertFalse(errs_ok, f"unexpected RAW error for {label} at stall=6: {errs_ok}")

    def test_fsel_fmnmx_to_xu_sfu_mio_and_self_under_6c(self):
        pairs = [
            ("FSEL->F2F", "FSEL R8, R4, R5, P0 | stall={s}\nF2F.F16.F32 R10, R8 | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FMNMX->F2F", "FMNMX R8, R4, R5, !PT | stall={s}\nF2F.F16.F32 R10, R8 | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FSEL->MUFU", "FSEL R8, R4, R5, P0 | stall={s}\nMUFU.EX2 R10, R8 | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FMNMX->MUFU", "FMNMX R8, R4, R5, !PT | stall={s}\nMUFU.EX2 R10, R8 | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FSEL->SHFL", "FSEL R8, R4, R5, P0 | stall={s}\nSHFL.BFLY PT, R10, R8, 0x2, 0x1f | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FMNMX->SHFL", "FMNMX R8, R4, R5, !PT | stall={s}\nSHFL.BFLY PT, R10, R8, 0x2, 0x1f | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FSEL->LDS addr", "FSEL R8, R4, R5, P0 | stall={s}\nLDS R10, [R8] | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FSEL->STS data", "FSEL R8, R4, R5, P0 | stall={s}\nSTS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FMNMX->STG data", "FMNMX R8, R4, R5, !PT | stall={s}\nSTG.E.SYS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("FSEL->FSEL", "FSEL R8, R4, R5, P0 | stall={s}\nFSEL R10, R8, R2, P1 | stall=4\nEXIT | stall=5"),
            ("FSEL->FMNMX", "FSEL R8, R4, R5, P0 | stall={s}\nFMNMX R10, R8, R2, !PT | stall=4\nEXIT | stall=5"),
            ("FMNMX->FSEL", "FMNMX R8, R4, R5, PT | stall={s}\nFSEL R10, R8, R2, P0 | stall=4\nEXIT | stall=5"),
            ("FMNMX->FMNMX", "FMNMX R8, R4, R5, PT | stall={s}\nFMNMX R10, R8, R2, !PT | stall=4\nEXIT | stall=5"),
        ]
        for label, tmpl in pairs:
            for bad_s in (4, 5):
                with self.subTest(case=label, stall=bad_s):
                    errs, _ = self._check(tmpl.format(s=bad_s))
                    self.assertTrue(errs, f"expected RAW error for {label} at stall={bad_s}")
            with self.subTest(case=label, stall=6):
                errs_ok, _ = self._check(tmpl.format(s=6))
                self.assertFalse(errs_ok, f"unexpected RAW error for {label} at stall=6: {errs_ok}")

    def test_fp16x2_to_mio_store_data_under_9c(self):
        cases = [
            ("HMUL2->STS", "HMUL2 R8, R4, R5 | stall={s}\nSTS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("HMUL2->STS.64 hi", "HMUL2 R9, R4, R5 | stall={s}\nSTS.64 [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("HFMA2->STS.64", "HFMA2 R8, R4, R5, R6 | stall={s}\nSTS.64 [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("HMUL2->STG", "HMUL2 R8, R4, R5 | stall={s}\nSTG.E.SYS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("HADD2->STS", "HADD2 R8, R4, R5 | stall={s}\nSTS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
        ]
        for label, tmpl in cases:
            for bad_s in (6, 8):
                with self.subTest(case=label, stall=bad_s):
                    errs, _ = self._check(tmpl.format(s=bad_s))
                    self.assertTrue(errs, f"expected <9c RAW error for {label} at stall={bad_s}")
            with self.subTest(case=label, stall=9):
                errs_ok, _ = self._check(tmpl.format(s=9))
                self.assertFalse(errs_ok, f"unexpected RAW error for {label} at stall=9: {errs_ok}")

    def test_int_prmt_to_mio_store_data_under_6c(self):
        cases = [
            ("PRMT->STS", "PRMT R8, R4, 0x5410, R5 | stall={s}\nSTS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("PRMT->STS.64 hi", "PRMT R9, R4, 0x5410, R5 | stall={s}\nSTS.64 [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("PRMT->STG.64", "PRMT R8, R4, 0x5410, R5 | stall={s}\nSTG.E.64.SYS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("IADD3->STS", "IADD3 R8, R4, R5, RZ | stall={s}\nSTS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
            ("LOP3->STG", "LOP3.LUT R8, R4, R5, RZ, 0xc0, !PT | stall={s}\nSTG.E.SYS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5"),
        ]
        for label, tmpl in cases:
            for bad_s in (4, 5):
                with self.subTest(case=label, stall=bad_s):
                    errs, _ = self._check(tmpl.format(s=bad_s))
                    self.assertTrue(errs, f"expected <6c RAW error for {label} at stall={bad_s}")
            with self.subTest(case=label, stall=6):
                errs_ok, _ = self._check(tmpl.format(s=6))
                self.assertFalse(errs_ok, f"unexpected RAW error for {label} at stall=6: {errs_ok}")

    def test_fp16x2_to_any_under_9c(self):
        cases = [
            ("HMUL2->HMUL2", "HMUL2 R8, R4, R5 | stall={s}\nHMUL2 R10, R8, R6 | stall=9\nEXIT | stall=5"),
            ("HMUL2->HFMA2", "HMUL2 R8, R4, R5 | stall={s}\nHFMA2 R10, R8, R6, R7 | stall=9\nEXIT | stall=5"),
            ("HMUL2->HADD2.F32", "HMUL2 R8, R4, R5 | stall={s}\nHADD2.F32 R10, R8.H0_H0, -RZ.H0_H0 | stall=9\nEXIT | stall=5"),
            ("HFMA2->HMUL2", "HFMA2 R8, R4, R5, R6 | stall={s}\nHMUL2 R10, R8, R7 | stall=9\nEXIT | stall=5"),
            ("HMUL2->HMMA", "HMUL2 R21, R4, R5 | stall={s}\nHMMA.884.F32.F32.STEP0 R0, R12.ROW, R20.ROW, R0 | stall=4\nEXIT | stall=5"),
            ("HMUL2->PRMT", "HMUL2 R8, R4, R5 | stall={s}\nPRMT R10, R8, 0x5410, RZ | stall=4\nEXIT | stall=5"),
            ("HFMA2->FADD", "HFMA2 R8, R4, R5, R6 | stall={s}\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5"),
            ("HMUL2->SHFL", "HMUL2 R8, R4, R5 | stall={s}\nSHFL.BFLY PT, R10, R8, 0x2, 0x1f | wr=0 stall=4\nEXIT | wait=1 stall=5"),
            ("HMUL2->LDS addr", "HMUL2 R8, R4, R5 | stall={s}\nLDS R10, [R8] | wr=0 stall=4\nEXIT | wait=1 stall=5"),
        ]
        for label, tmpl in cases:
            for bad_s in (6, 8):
                with self.subTest(case=label, stall=bad_s):
                    errs, _ = self._check(tmpl.format(s=bad_s))
                    self.assertTrue(errs, f"expected <9c RAW error for {label} at stall={bad_s}")
            with self.subTest(case=label, stall=9):
                errs_ok, _ = self._check(tmpl.format(s=9))
                self.assertFalse(errs_ok, f"unexpected RAW error for {label} at stall=9: {errs_ok}")

    def test_cross_pipe_int_to_fp32_and_falu(self):
        iadd_cases = [
            ("IADD3->FADD", "IADD3 R8, R4, R5, RZ | stall={s}\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5"),
            ("IADD3->FMNMX", "IADD3 R8, R4, R5, RZ | stall={s}\nFMNMX R10, R8, R2, !PT | stall=4\nEXIT | stall=5"),
            ("IADD3->FSEL", "IADD3 R8, R4, R5, RZ | stall={s}\nFSEL R10, R8, R2, P0 | stall=4\nEXIT | stall=5"),
        ]
        for label, tmpl in iadd_cases:
            with self.subTest(case=label, stall=4):
                errs, _ = self._check(tmpl.format(s=4))
                self.assertTrue(errs, f"expected <5c RAW error for {label} at stall=4")
            with self.subTest(case=label, stall=5):
                errs_ok, _ = self._check(tmpl.format(s=5))
                self.assertFalse(errs_ok, f"unexpected RAW error for {label} at stall=5: {errs_ok}")

        non_iadd_cases = [
            ("LOP3->FADD", "LOP3.LUT R8, R4, 0x3f, R5, 0xea, !PT | stall={s}\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5"),
            ("SEL->FADD", "SEL R8, RZ, R4, P0 | stall={s}\nFADD R10, R10, R8 | stall=4\nEXIT | stall=5"),
            ("SEL->FMNMX", "SEL R8, R5, R4, P0 | stall={s}\nFMNMX R10, R10, R8, !PT | stall=4\nEXIT | stall=5"),
            ("PRMT->FADD", "PRMT R8, R4, 0x5410, R5 | stall={s}\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5"),
            ("SHF->FMUL", "SHF.R.U32.HI R8, RZ, 0x8, R4 | stall={s}\nFMUL R10, R8, R2 | stall=4\nEXIT | stall=5"),
        ]
        for label, tmpl in non_iadd_cases:
            for bad_s in (4, 5):
                with self.subTest(case=label, stall=bad_s):
                    errs, _ = self._check(tmpl.format(s=bad_s))
                    self.assertTrue(errs, f"expected <6c RAW error for {label} at stall={bad_s}")
            with self.subTest(case=label, stall=6):
                errs_ok, _ = self._check(tmpl.format(s=6))
                self.assertFalse(errs_ok, f"unexpected RAW error for {label} at stall=6: {errs_ok}")

        # Same-pipe INT -> INT remains 4c (incl. PRMT and SEL).
        same_pipe_ok = [
            "PRMT R8, R4, 0x4140, RZ | stall=4\nLOP3.LUT R8, R8, R5, RZ, 0xfc, !PT | stall=4\nEXIT | stall=5",
            "SEL R8, R4, R5, P0 | stall=4\nIADD3 R10, R8, R2, RZ | stall=4\nEXIT | stall=5",
        ]
        for src in same_pipe_ok:
            errs_same, _ = self._check(src)
            self.assertFalse(errs_same, f"same-pipe INT @ 4c must stay allowed: {errs_same}")

    def test_scoreboard_barrier_arm_window_under_2c(self):
        # GV100 silicon law: rd_bar < 6 or wr_bar < 6 with stall < 2 immediately before
        # a direct CFG successor waiting on (1 << bar) races the barrier arm window.
        bad_cases = [
            ("STG rd=5 st=1 -> EXIT wait=32", "STG.E.64.SYS [R4], R8 | rd=5 stall={s}\nEXIT | wait=32 stall=5"),
            ("pred STG rd=5 st=1 -> NOP wait=32", "@P4 STG.E.64.SYS [R4], R8 | rd=5 stall={s}\nNOP | wait=32 stall=1\nEXIT | stall=5"),
            ("STS rd=2 st=1 -> NOP wait=4", "STS [R4], R8 | rd=2 stall={s}\nNOP | wait=4 stall=1\nEXIT | stall=5"),
            ("STG rd=5 st=1 -> multi-bit wait", "STG.E.64.SYS [R4], R8 | rd=5 stall={s}\nNOP | wait=34 stall=1\nEXIT | stall=5"),
            ("LDG wr=0 st=1 -> FMUL wait=1", "LDG.E.SYS R10, [R4] | wr=0 stall={s}\nFMUL R12, R6, R6 | wait=1 stall=6\nEXIT | stall=5"),
            ("LDS wr=3 st=1 -> IADD3 wait=8", "LDS R10, [R4] | wr=3 stall={s}\nIADD3 R12, R6, R2, RZ | wait=8 stall=4\nEXIT | stall=5"),
            ("MUFU wr=1 st=1 -> FADD wait=2", "MUFU.RCP R10, R4 | wr=1 stall={s}\nFADD R12, R10, R2 | wait=2 stall=4\nEXIT | stall=5"),
            ("SHFL wr=4 st=1 -> FMUL wait=16", "SHFL.BFLY PT, R10, R4, 0x1, 0x1f | wr=4 stall={s}\nFMUL R12, R10, R2 | wait=16 stall=4\nEXIT | stall=5"),
        ]
        for label, tmpl in bad_cases:
            for bad_s in (0, 1):
                with self.subTest(case=label, stall=bad_s):
                    errs, _ = self._check(tmpl.format(s=bad_s))
                    self.assertTrue(errs, f"expected arm-window error for {label} at stall={bad_s}")
                    self.assertTrue(any("arm-window" in msg for _, _, msg in errs), f"unexpected msg: {errs}")
            with self.subTest(case=label, stall=2):
                errs_ok, _ = self._check(tmpl.format(s=2))
                self.assertFalse(errs_ok, f"unexpected error for {label} at stall=2: {errs_ok}")

        # Negative controls: distinct barrier bit, intervening instruction, or dual-bar wr+rd.
        ok_cases = [
            "STG.E.64.SYS [R4], R8 | rd=5 stall=1\nNOP | wait=1 stall=1\nEXIT | wait=32 stall=5",
            "LDG.E.SYS R10, [R4] | wr=0 stall=1\nLDG.E.SYS R11, [R4+0x80] | wr=1 stall=1\nFMUL R12, R10, R10 | wait=1 stall=6\nEXIT | wait=2 stall=5",
            "STG.E.64.SYS [R4], R8 | rd=5 stall=1\nSTG.E.64.SYS [R4+0x10], R10 | rd=5 stall=2\nEXIT | wait=32 stall=5",
        ]
        for src in ok_cases:
            errs_ok, wars_ok = self._check(src)
            self.assertFalse(errs_ok, f"expected clean arm-window control: {errs_ok}")
            self.assertFalse(wars_ok, f"unexpected WAR: {wars_ok}")

        # Dual barrier (both wr and rd) with stall=1 before wait on both flags both barriers.
        errs_dual, _ = self._check("LDG.E.128.SYS R8, [R4] | wr=0 rd=1 stall=1\nEXIT | wait=3 stall=5")
        self.assertEqual(len(errs_dual), 2, f"expected both wr and rd arm-window errors, got: {errs_dual}")

        # Branch-target CFG edge: unconditional BRA target does not falsely trigger on dead fallthrough.
        errs_dead, _ = self._check("STG.E.64.SYS [R4], R8 | rd=5 stall=2\nBRA done | stall=4\nNOP | wait=32 stall=1\ndone: EXIT | wait=32 stall=5")
        self.assertFalse(errs_dead, f"unexpected error: {errs_dead}")

    def test_no_legacy_fmnmx_allowlist_remains(self):
        # All 46 pre-existing FMNMX <6c sites have been raised to >=6c; no bypass table exists.
        self.assertFalse(hasattr(check_raw_sm70, "LEGACY_FMNMX_RAW_ALLOWLIST"))
        self.assertFalse(hasattr(check_raw_sm70, "_split_legacy_fmnmx"))


@unittest.skipUnless(shutil.which("nm") and shutil.which("objcopy"), "requires GNU binutils nm and objcopy")
class AuditorCliElfTests(unittest.TestCase):
    """End-to-end CLI tests against synthetic ELF64 .o images."""

    def _run(self, script, *args, env=None):
        return subprocess.run(
            [sys.executable, "-B", str(TOOLCHAIN_DIR / script), *map(str, args)],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_cli_builtin_positive_and_negative_elf(self):
        clean_k = sm70(
            "IADD3 R8, R4, R5, RZ | stall=6\n"
            "LDG.E.128.SYS R12, [R8] | wr=0 rd=1 stall=4\n"
            "EXIT | wait=3 stall=5"
        )
        bad_audit_k = sm70(
            "IADD3 R8, R4, R5, RZ | stall=4\n"
            "FADD R10, R8, R2 | stall=4\n"
            "EXIT | stall=5"
        )
        bad_war_k = sm70(
            "STG.E.128.SYS [R4], R8 | rd=1 stall=6\n"
            "IADD3 R10, R10, 0x1, RZ | stall=4\n"
            "EXIT | wait=2 stall=5"
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            clean_obj = tdp / "clean.o"
            bad_audit_obj = tdp / "bad_audit.o"
            bad_war_obj = tdp / "bad_war.o"
            clean_obj.write_bytes(build_minimal_rodata_elf([("k_clean", clean_k)]))
            bad_audit_obj.write_bytes(build_minimal_rodata_elf([("k_bad_i2f", bad_audit_k)]))
            bad_war_obj.write_bytes(build_minimal_rodata_elf([("k_bad_war", bad_war_k)]))

            # Clean ELF passes both auditors under --disasm builtin
            r1 = self._run("audit_sass_sm70.py", "--disasm", "builtin", clean_obj, clean_obj)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertIn("[disasm=builtin-codec", r1.stdout)

            r2 = self._run("check_raw_sm70.py", "--disasm", "builtin", clean_obj)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("0 CFG RAW errors", r2.stdout)

            # Negative ELF fails audit_sass_sm70.py with IADD3->FP32 hazard
            r3 = self._run("audit_sass_sm70.py", "--disasm", "builtin", bad_audit_obj, bad_audit_obj)
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("IADD3->FP32", r3.stderr)

            # Mismatched linked executable fails audit_sass_sm70.py completeness guard
            r4 = self._run("audit_sass_sm70.py", "--disasm", "builtin", clean_obj, bad_war_obj)
            self.assertNotEqual(r4.returncode, 0)
            self.assertIn("does not contain the complete kernel section", r4.stderr)

            # Negative ELF fails check_raw_sm70.py with MIO WAR error
            r5 = self._run("check_raw_sm70.py", "--disasm", "builtin", bad_war_obj)
            self.assertEqual(r5.returncode, 1)
            self.assertIn("CFG MIO-addr/src WAR errors", r5.stdout)

            # Explicit --disasm nvdisasm MUST fail closed when nvdisasm is missing
            r6 = self._run(
                "audit_sass_sm70.py", "--disasm", "nvdisasm",
                "--nvdisasm", "/nonexistent/nvdisasm", clean_obj, clean_obj,
            )
            self.assertNotEqual(r6.returncode, 0)
            self.assertIn("not found", r6.stderr)

            r7 = self._run(
                "check_raw_sm70.py", "--disasm", "nvdisasm",
                "--nvdisasm", "/nonexistent/nvdisasm", clean_obj,
            )
            self.assertNotEqual(r7.returncode, 0)
            self.assertIn("not found", r7.stderr)

            # All kernels (including previously allowlisted names) fail closed on <6c FSEL/FMNMX, <9c HMUL2->STS, <6c PRMT->STS
            bad_falu_obj = tdp / "bad_falu.o"
            bad_falu_obj.write_bytes(build_minimal_rodata_elf([
                ("k_new_fsel_sub", sm70("FSEL R8, R4, R5, P0 | stall=4\nFADD R10, R6, -R8 | stall=4\nEXIT | stall=5")),
                ("k_pr7_kv_pack_fp4_nope_sm70", sm70("FMNMX R20, R20, R25, !PT | stall=4\nF2F.F16.F32 R20, R20 | wr=0 stall=4\nEXIT | wait=1 stall=5")),
                ("k_new_hmul2_sts", sm70("HMUL2 R8, R4, R5 | stall=8\nSTS.64 [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5")),
                ("k_new_prmt_sts", sm70("PRMT R8, R4, 0x5410, R5 | stall=5\nSTS [R2], R8 | rd=0 stall=4\nEXIT | wait=1 stall=5")),
            ]))
            r8 = self._run("check_raw_sm70.py", "--disasm", "builtin", bad_falu_obj)
            self.assertEqual(r8.returncode, 1)
            self.assertIn("4 kernels checked, 4 CFG RAW errors", r8.stdout)
            self.assertNotIn("WARN", r8.stdout)



    def test_disasm_auto_and_non_executable_nvdisasm(self):
        clean_k = sm70("IADD3 R8, R4, R5, RZ | stall=4\nEXIT | stall=5")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            clean_obj = tdp / "clean.o"
            clean_obj.write_bytes(build_minimal_rodata_elf([("k_clean", clean_k)]))
            non_exec = tdp / "not_executable_nvdisasm"
            non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            non_exec.chmod(0o644)

            env = dict(os.environ)
            env["NVDISASM"] = str(non_exec)

            # --disasm auto must NOT crash with PermissionError on a non-executable file
            r1 = self._run("audit_sass_sm70.py", "--disasm", "auto", clean_obj, clean_obj, env=env)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertIn("[disasm=builtin-codec", r1.stdout)

            r2 = self._run("check_raw_sm70.py", "--disasm", "auto", clean_obj, env=env)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("[disasm=builtin-codec", r2.stdout)

            # --disasm nvdisasm must fail closed cleanly on a non-executable file
            r3 = self._run("audit_sass_sm70.py", "--disasm", "nvdisasm", clean_obj, clean_obj, env=env)
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("not found", r3.stderr)

            r4 = self._run("check_raw_sm70.py", "--disasm", "nvdisasm", clean_obj, env=env)
            self.assertNotEqual(r4.returncode, 0)
            self.assertIn("not found", r4.stderr)

    def test_cli_mock_nvdisasm_backend_positive_and_negative(self):
        clean_k = sm70("IADD3 R8, R4, R5, RZ | stall=6\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5")
        bad_k = sm70("IADD3 R8, R4, R5, RZ | stall=4\nFADD R10, R8, R2 | stall=4\nEXIT | stall=5")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            clean_obj = tdp / "clean.o"
            bad_obj = tdp / "bad.o"
            clean_obj.write_bytes(build_minimal_rodata_elf([("k_clean", clean_k)]))
            bad_obj.write_bytes(build_minimal_rodata_elf([("k_bad", bad_k)]))

            # Mock executable behaving like `nvdisasm -b SM70 <bin>` using codec.py
            mock = tdp / "mock_nvdisasm"
            mock.write_text(
                f"#!{sys.executable}\n"
                f"import sys\n"
                f"from pathlib import Path\n"
                f"sys.path.insert(0, {str(TOOLCHAIN_DIR)!r})\n"
                f"from codec import instructions\n"
                f"assert sys.argv[1:3] == ['-b', 'SM70'], sys.argv\n"
                f"raw = Path(sys.argv[3]).read_bytes()\n"
                f"for ins in instructions(raw, arch='SM70'):\n"
                f"    op = ins.text('SM70').split(' | ', 1)[0]\n"
                f"    print(f'/*{{ins.pc:04x}}*/ {{op}} ;')\n",
                encoding="utf-8",
            )
            mock.chmod(mock.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            env = dict(os.environ)
            env["NVDISASM"] = str(mock)

            # --disasm auto MUST choose external nvdisasm (no builtin banner) when NVDISASM is executable
            r1 = self._run("audit_sass_sm70.py", "--disasm", "auto", clean_obj, clean_obj, env=env)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertNotIn("[disasm=builtin-codec", r1.stdout)

            r2 = self._run("check_raw_sm70.py", "--disasm", "auto", clean_obj, env=env)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertNotIn("[disasm=builtin-codec", r2.stdout)

            # --disasm nvdisasm catches real hazard via external nvdisasm output
            r3 = self._run("audit_sass_sm70.py", "--disasm", "nvdisasm", "--nvdisasm", mock, bad_obj, bad_obj)
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("IADD3->FP32", r3.stderr)

    def test_sm70_examples_pass_all_auditors(self):
        for name in ("nvlink_add1_sm70.sass", "hmma_884_sm70.sass"):
            with self.subTest(example=name):
                src = (REPO_ROOT / "examples" / name).read_text(encoding="utf-8")
                raw = sm70(src)
                audit_sass_sm70.audit_blob(raw, [(0, "k_" + name.split(".")[0])], disasm_mode="builtin")
                dis = check_raw_sm70.disassemble_chunk(raw, backend="builtin")
                errs, wars = check_raw_sm70.analyze_kernel(raw, dis)
                self.assertEqual(errs, set())
                self.assertEqual(wars, set())

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld") and shutil.which("file") and shutil.which("readelf"),
        "requires nasm, ld, file, and readelf",
    )
    def test_verify_static_elf_rejects_unstripped_binary(self):
        script = REPO_ROOT / "tests/verify_static_elf.sh"
        asm_src = (
            "bits 64\n"
            "section .rodata\n"
            "msg: db 'ok', 0\n"
            "section .text\n"
            "global _start\n"
            "_start:\n"
            "    mov eax, 60\n"
            "    xor edi, edi\n"
            "    syscall\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "tiny.asm"
            obj = tdp / "tiny.o"
            unstripped = tdp / "tiny_unstripped"
            stripped = tdp / "tiny_stripped"
            src.write_text(asm_src, encoding="utf-8")
            subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(obj), str(src)], check=True)
            subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(unstripped), str(obj)], check=True)
            subprocess.run(["ld", "-static", "-nostdlib", "-s", "-z", "noexecstack", "-o", str(stripped), str(obj)], check=True)

            bad = subprocess.run(["bash", str(script), str(unstripped)], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0, "verify_static_elf.sh must reject unstripped binaries")
            self.assertIn("not stripped", bad.stderr)

            good = subprocess.run(["bash", str(script), str(stripped)], capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)


if __name__ == "__main__":
    unittest.main()
