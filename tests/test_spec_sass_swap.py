# SPDX-License-Identifier: MIT
"""CPU-only contract & ELF adjacency verification for QMDv02_02 binary hot-swap."""
import pathlib
import re
import struct
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "voltasm"
OBJ = ROOT / "build" / "kernels_all_q38.o"
INC = ROOT / "engine" / "qwen38" / "spec_sass_swap.inc"
NVRM = ROOT / "engine" / "driver" / "nvrm.asm"


def _elf_rodata_k_symbols(obj_path: pathlib.Path):
    raw = obj_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", raw, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    secs = [struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    shstr_off = secs[e_shstrndx][4]

    def cstr(base, idx):
        return raw[base + idx : raw.index(b"\x00", base + idx)].decode("utf-8")

    ridx, ro_len, sym, str_off = -1, 0, None, 0
    for i, s in enumerate(secs):
        if cstr(shstr_off, s[0]) == ".rodata":
            ridx, ro_len = i, s[5]
        elif s[1] == 2:
            sym, str_off = s, secs[s[6]][4]
    so, ss, se = sym[4], sym[5], sym[9]
    ks = []
    for p in range(so, so + ss, se):
        n, inf, _o, sh, v, _sz = struct.unpack_from("<IBBHQQ", raw, p)
        if sh == ridx and (inf >> 4) == 1:
            nm = cstr(str_off, n)
            if nm.startswith("k_") and not nm.endswith(("_end", "_size", "_start")):
                ks.append((v, nm))
    ks.sort()
    return ks, ro_len


class TestSpecSassSwapContract(unittest.TestCase):
    def test_01_qmd_prog_addr_and_cache_inv_constants(self):
        inc = INC.read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: MIT", inc)
        # QMDv02_02 dw48..dw49 = offset 192, 49-bit mask matching nvrm.asm
        self.assertRegex(inc, r"%define\s+SSW_QMD_PROG_ADDR_OFF\s+192\b")
        self.assertIn("0x0001FFFFFFFFFFFF", inc)
        nvrm = NVRM.read_text(encoding="utf-8")
        self.assertIn("mov     [rbx + 48*4], esi", nvrm)
        self.assertIn("and     eax, 0x1ffff", nvrm)
        self.assertIn("mov     [rbx + 49*4], eax", nvrm)
        # Must invalidate both shader I$/D$/C$ (0x1698=0x1011) and SKED (0x0298)
        self.assertIn("NVC3C0_INV_SHADER_CACHES_NO_WFI", inc)
        self.assertIn("NVC3C0_INV_ALL_CACHES_VAL", inc)
        self.assertIn("NVC3C0_INVALIDATE_SKED_CACHES", inc)
        # Must use dedicated non-zero pushbuffer slot so static CTRL_PB_OFF (+0) is never clobbered
        self.assertIn("add     r8, CTRL_PB_SSW_OFF", inc)
        eng = (ROOT / "engine" / "qwen38" / "qwen38_engine.asm").read_text(encoding="utf-8")
        m = re.search(r"%define\s+CTRL_PB_SSW_OFF\s+(0x[0-9a-fA-F]+|\d+)", eng)
        self.assertIsNotNone(m)
        off = int(m.group(1), 0)
        self.assertGreaterEqual(off, 0x0A00)
        self.assertLess(off + 48, 0x1000)
        # Length-preserving Volta Law 5 check
        self.assertIn("cmp     r15d, [rbx + SSWK_N_SLOTS]", inc)
        # Stall inflation caps at 11 (< 12 so legal with no_yield == 1 per Law 1)
        self.assertIn("mov     rcx, 11", inc)

    @unittest.skipUnless(sys.platform.startswith("linux") and OBJ.is_file(), "Fresh Linux kernels_all_q38.o required")
    def test_02_kmeta_table_exact_symbol_adjacency_and_size(self):
        inc = INC.read_text(encoding="utf-8")
        pairs = re.findall(r"^\s*dq\s+(k_[a-zA-Z0-9_]+)\s*,\s*(k_[a-zA-Z0-9_]+)\s*,\s*s_ssw_k\d+\s*,\s*(\d+)\s*,\s*(\d+)", inc, re.M)
        self.assertEqual(len(pairs), 14)
        ks, _ro_len = _elf_rodata_k_symbols(OBJ)
        pos_map = {nm: i for i, (_off, nm) in enumerate(ks)}
        for start_sym, next_sym, l_start, l_end in pairs:
            with self.subTest(kernel=start_sym):
                self.assertIn(start_sym, pos_map)
                self.assertIn(next_sym, pos_map)
                i = pos_map[start_sym]
                self.assertEqual(ks[i + 1][1], next_sym, f"{start_sym} next symbol drifted")
                nbytes = ks[i + 1][0] - ks[i][0]
                self.assertGreater(nbytes, 0)
                self.assertLessEqual(nbytes, 0x10000)
                self.assertEqual(nbytes % 16, 0)
                nslots = nbytes // 16
                self.assertLess(int(l_start), int(l_end))
                self.assertLess(int(l_end), nslots)

    @unittest.skipUnless(sys.platform.startswith("linux") and BIN.is_file(), "Linux static ELF required")
    def test_03_help_lists_swap_flags(self):
        r = subprocess.run([str(BIN), "--help"], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        out = r.stdout + r.stderr
        self.assertIn("--spec-swap", out)
        self.assertIn("--bench-spec-swap", out)


if __name__ == "__main__":
    unittest.main()
