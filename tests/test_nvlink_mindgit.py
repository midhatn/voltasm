# SPDX-License-Identifier: MIT
"""CPU-only contract & CLI fail-closed tests for the NVLink Mind-Git rollback vault."""
import os
import pathlib
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "voltasm"
INC = ROOT / "engine" / "qwen38" / "spec_sass_mindgit.inc"
ENG = ROOT / "engine" / "qwen38" / "qwen38_engine.asm"
MAIN = ROOT / "engine" / "qwen38" / "main.asm"
ACE = ROOT / "engine" / "driver" / "async_ce_nvrm.inc"
VIS = ROOT / "engine" / "qwen38" / "vision_engine.inc"


def _run_cli(args):
    return subprocess.run(
        [str(BIN), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=10,
    )


class TestNvlinkMindGitContract(unittest.TestCase):
    def test_01_source_constants_and_non_overlapping_ace_offsets(self):
        inc = INC.read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: MIT", inc)
        # Strict NON_PIPELINED 2D pitch copy (0x00000382 = PITCH_BOTH|MULTI_LINE|NON_PIPELINED)
        self.assertIn("0x00000382", inc)
        # Active GDN slice covers conv0 + ssm + conv1 (0x4DD0000 <= ST_TOTAL_BYTES 0x5000000)
        m_dma = re.search(r"%define\s+MG_HALF_GDN_DMA\s+(0x[0-9A-Fa-f]+)", inc)
        m_str = re.search(r"%define\s+MG_HALF_GDN_STRIDE\s+(0x[0-9A-Fa-f]+)", inc)
        self.assertIsNotNone(m_dma)
        self.assertIsNotNone(m_str)
        dma = int(m_dma.group(1), 16)
        stride = int(m_str.group(1), 16)
        self.assertEqual(dma, 0x04B00000 + 48 * 3 * 5120 * 4)
        self.assertLessEqual(dma, stride)
        self.assertLessEqual(stride, 0x05000000)
        self.assertEqual(stride % 0x200000, 0)

        # Verify dedicated ACE_PB_VA offsets do not collide with default or vision offsets
        m_pb = re.search(r"%define\s+MG_ACE_PB_OFF\s+(0x[0-9A-Fa-f]+)", inc)
        m_sem = re.search(r"%define\s+MG_ACE_SEM_OFF\s+(0x[0-9A-Fa-f]+)", inc)
        mg_pb = int(m_pb.group(1), 16)
        mg_sem = int(m_sem.group(1), 16)
        ace = ACE.read_text(encoding="utf-8")
        vis = VIS.read_text(encoding="utf-8")
        ace_sem = int(re.search(r"%define\s+ACE_HOST_SEM_OFF\s+(0x[0-9A-Fa-f]+)", ace).group(1), 16)
        vis_pb1 = int(re.search(r"%define\s+VIS_ACE_PB1_OFF\s+(0x[0-9A-Fa-f]+)", vis).group(1), 16)
        vis_sem = int(re.search(r"%define\s+VIS_ACE_SEM_OFF\s+(0x[0-9A-Fa-f]+)", vis).group(1), 16)
        self.assertGreaterEqual(mg_pb, vis_pb1 + 0x400)
        self.assertLess(mg_pb + 0x2000, ace_sem)
        self.assertNotIn(mg_sem, (ace_sem, vis_sem))
        self.assertGreaterEqual(mg_sem, vis_sem + 0x100)

    def test_02_mg_slot_layout_is_128_bytes(self):
        inc = INC.read_text(encoding="utf-8")
        self.assertRegex(inc, r"%define\s+MG_SLOT_SIZE\s+128\b")
        # tok_sha256[32] at +80 -> ends at 112 <= 128
        m = re.search(r"%define\s+MGS_TOK_SHA256\s+(\d+)", inc)
        self.assertEqual(int(m.group(1)), 80)
        # Terminates pushbuffer with strict flush+rel (Volta Law 9) and flushes GPU 0 L1D on restore
        self.assertIn("ace_pb_emit_flush_rel_overwrite", inc)
        self.assertIn("NVC3C0_INV_SHADER_CACHES_NO_WFI", inc)
        self.assertIn("NVC3C0_INV_GLOBAL_DATA_VAL", inc)
        # mg_inv_gpu0_l1d must use dedicated CTRL_PB_MG_OFF so static CTRL_PB_OFF (+0) is never clobbered
        m_fn = re.search(r"(?m)^mg_inv_gpu0_l1d:.*?(?=^\S+:)", inc, re.S)
        self.assertIsNotNone(m_fn)
        fn_body = m_fn.group(0)
        self.assertRegex(fn_body, r"add\s+r8,\s*CTRL_PB_MG_OFF\b")
        self.assertLess(
            fn_body.index("CTRL_SEM_OFF"),
            fn_body.index("CTRL_PB_MG_OFF"),
            "CTRL_SEM_OFF must be computed from G_CTRL_VA before offsetting r8",
        )
        eng = ENG.read_text(encoding="utf-8")
        m_mg = re.search(r"%define\s+CTRL_PB_MG_OFF\s+(0x[0-9A-Fa-f]+|\d+)", eng)
        m_ssw = re.search(r"%define\s+CTRL_PB_SSW_OFF\s+(0x[0-9A-Fa-f]+|\d+)", eng)
        self.assertIsNotNone(m_mg)
        self.assertIsNotNone(m_ssw)
        mg_off = int(m_mg.group(1), 0)
        ssw_off = int(m_ssw.group(1), 0)
        self.assertGreaterEqual(mg_off, 0x0A80)
        self.assertLess(mg_off + 40, 0x1000)
        self.assertTrue(
            mg_off >= ssw_off + 48 or ssw_off >= mg_off + 40,
            f"CTRL_PB_MG_OFF ({mg_off:#x}..{mg_off + 40:#x}) overlaps CTRL_PB_SSW_OFF ({ssw_off:#x}..{ssw_off + 48:#x})",
        )

    def test_03_plain_tp1_contract_preserved(self):
        eng = ENG.read_text(encoding="utf-8")
        self.assertIn('%include "spec_sass_mindgit.inc"', eng)
        # Plain --single-card (g_nvl_vault_slots == 0) must still jump to .skip_peer_init
        self.assertIn("g_nvl_vault_slots", eng)
        self.assertIn(".skip_peer_init", eng)
        self.assertIn("call    mg_state_alloc_flags", eng)

    @unittest.skipUnless(sys.platform.startswith("linux") and BIN.is_file(), "Linux static ELF binary required")
    def test_04_cli_help_lists_vault_flags(self):
        r = _run_cli(["--help"])
        out = r.stdout + r.stderr
        self.assertIn("--nvlink-vault", out)
        self.assertIn("--nvlink-vault-full", out)
        self.assertIn("--bench-nvlink-vault", out)

    @unittest.skipUnless(sys.platform.startswith("linux") and BIN.is_file(), "Linux static ELF binary required")
    def test_05_cli_fail_closed_validation(self):
        cases = [
            (["-m", "nonexistent", "--nvlink-vault"], "--nvlink-vault requires --single-card"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault", "0"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault", "65"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault", "abc"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault-full"], "--nvlink-vault-full requires --nvlink-vault"),
            (["-m", "nonexistent", "--bench-nvlink-vault"], "--bench-nvlink-vault requires --single-card --nvlink-vault"),
            (["-m", "nonexistent", "--single-card", "--bench-nvlink-vault"], "--bench-nvlink-vault requires --single-card --nvlink-vault"),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                r = _run_cli(args)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(expected, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
