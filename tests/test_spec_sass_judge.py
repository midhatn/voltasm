#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only contract, SM70 SASS audit, and SIMT emulator tests for spec_sass_judge.inc."""
from __future__ import annotations

import pathlib
import re
import struct
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent


def _locate_paths():
    """Support both repository tests/ placement and sibling staging directories."""
    if (HERE.parent / "toolchain").is_dir() and (
        HERE.parent / "engine" / "qwen38" / "spec_sass_judge.inc"
    ).is_file():
        root = HERE.parent
        inc = root / "engine" / "qwen38" / "spec_sass_judge.inc"
        return root, inc
    if (HERE / "spec_sass_judge.inc").is_file() and (
        HERE.parent / "voltasm" / "toolchain"
    ).is_dir():
        return HERE.parent / "voltasm", HERE / "spec_sass_judge.inc"
    raise RuntimeError(f"Unable to locate voltasm toolchain and spec_sass_judge.inc from {HERE}")


ROOT, INC = _locate_paths()
TOOLCHAIN = ROOT / "toolchain"
if str(TOOLCHAIN) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN))

import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402


def extract_cmp_kernel_bytes(inc_text: str) -> bytes:
    """Extract raw 16-byte SM70 (lo, hi) pairs between ssj_k_cmp_u32_sm70 labels."""
    m = re.search(
        r"^ssj_k_cmp_u32_sm70:\s*\n(.*?)^ssj_k_cmp_u32_sm70_end:\s*$",
        inc_text,
        re.M | re.S,
    )
    if not m:
        raise AssertionError("ssj_k_cmp_u32_sm70 .. ssj_k_cmp_u32_sm70_end block not found")
    body = m.group(1)
    out = bytearray()
    dq_rx = re.compile(r"^\s*dq\s+(0x[0-9a-fA-F]+)\s*,\s*(0x[0-9a-fA-F]+)")
    for line in body.splitlines():
        dm = dq_rx.match(line)
        if dm:
            lo = int(dm.group(1), 16)
            hi = int(dm.group(2), 16)
            out.extend(struct.pack("<QQ", lo, hi))
    return bytes(out)


def ref_compare_u32(a, b, is_fp16: int):
    bad = 0
    nan = 0
    xor_acc = 0
    first_idx = 0xFFFFFFFF
    for i, (va, vb) in enumerate(zip(a, b)):
        diff = va ^ vb
        xor_acc ^= diff
        word_nan = 0
        if is_fp16:
            for w in (va, vb):
                if (w & 0x7FFF) >= 0x7C00:
                    word_nan += 1
                if ((w >> 16) & 0x7FFF) >= 0x7C00:
                    word_nan += 1
        else:
            for w in (va, vb):
                if (w & 0x7FFFFFFF) >= 0x7F800000:
                    word_nan += 1
        if diff:
            bad += 1
        nan += word_nan
        if (diff or word_nan) and first_idx == 0xFFFFFFFF:
            first_idx = i
    return (bad, nan, first_idx, xor_acc)


class TestSpecSassJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = INC.read_bytes()
        cls.text = cls.raw.decode("utf-8")
        cls.cmp_bytes = extract_cmp_kernel_bytes(cls.text)

    def test_01_spdx_lf_and_hygiene(self):
        self.assertNotIn(b"\r\n", self.raw, "spec_sass_judge.inc must use pure LF endings")
        self.assertTrue(
            self.text.startswith("; SPDX-License-Identifier: MIT\n"),
            "missing MIT SPDX header on line 1",
        )
        # Zero internal plan labels (two-word plan-letter markers)
        self.assertIsNone(re.search(r"\bP" + r"R\s+[A-F]\b", self.text))
        # Zero libc / CUDA API calls, private IPs, or local user paths
        self.assertIsNone(re.search(r"\b(?:cuModuleLoad|cudaMemcpy|malloc|printf|dlopen)\b", self.text))
        self.assertIsNone(
            re.search(
                r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b",
                self.text,
            )
        )
        self.assertIsNone(re.search(r"/home/[A-Za-z0-9_.-]+|/mnt/[A-Za-z0-9_.-]+|[A-Za-z]:[/\\]Users[/\\]", self.text))
        # Also verify pure LF on this test file itself
        self.assertNotIn(b"\r\n", pathlib.Path(__file__).read_bytes())

    def test_02_nasm_werror_and_include_guard(self):
        self.assertIn("%ifndef SPEC_SASS_JUDGE_INC", self.text)
        self.assertIn("%define SPEC_SASS_JUDGE_INC", self.text)
        self.assertIn("%endif ; SPEC_SASS_JUDGE_INC", self.text)
        # Never use [rel sym + reg*scale] (fails NASM x86-64 RIP-relative addressing)
        code_lines = [ln.split(";", 1)[0] for ln in self.text.splitlines()]
        for idx, cl in enumerate(code_lines, 1):
            self.assertIsNone(
                re.search(r"\[rel\s+[^]]*\*", cl),
                f"line {idx}: illegal RIP-relative indexed addressing: {cl.strip()}",
            )
        # In .bss, only alignb is allowed (never align)
        in_bss = False
        for idx, cl in enumerate(code_lines, 1):
            st = cl.strip()
            if st.startswith("section "):
                in_bss = st == "section .bss"
                continue
            if in_bss:
                self.assertIsNone(
                    re.match(r"^align\s+\d+", st),
                    f"line {idx}: use alignb instead of align inside .bss",
                )
        # Never emit literal "0x" directly before sys_print_hex64
        self.assertIsNone(re.search(r'0x"\s*,\s*0\s*$', self.text, re.M))

    def test_03_contract_constants_dma_banlist_and_no_gctrl_clobber(self):
        # 256-entry SHA-256 candidate ban-list = 8 KiB ring
        self.assertRegex(self.text, r"%define\s+SSJ_BAN_CAP\s+256\b")
        self.assertRegex(self.text, r"%define\s+SSJ_SHA256_BYTES\s+32\b")
        self.assertIn("g_ssj_ban_hashes:", self.text)
        self.assertIn("g_ssj_ban_count:", self.text)
        self.assertIn("g_ssj_ban_head:", self.text)
        # Dedicated 4 MiB GPU_ALLOC_PEER staging slab (4 x 1 MiB slices)
        self.assertRegex(self.text, r"%define\s+SSJ_STAGE_TOTAL_BYTES\s+0x400000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_STAGE_SLICE_BYTES\s+0x100000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_STAGE_X_OFF\s+0x000000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_STAGE_YCAND_OFF\s+0x100000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_STAGE_YGOLD_OFF\s+0x200000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_STAGE_AUX_OFF\s+0x300000\b")
        # Dedicated 64 KiB control slab offsets match specification and never overlap
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_SLAB_BYTES\s+0x10000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_PB_GPU1_OFF\s+0x0000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_SEM_GPU1_OFF\s+0x1000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_VERDICT_OFF\s+0x2000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_TS_A_OFF\s+0x2100\b")
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_TS_B_OFF\s+0x2200\b")
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_PB_GPU0_DMA_OFF\s+0x3000\b")
        self.assertRegex(self.text, r"%define\s+SSJ_CTRL_SEM_GPU0_DMA_OFF\s+0x4000\b")
        # Strictly NEVER write to GPU 0's static G_CTRL_VA pushbuffer
        code_only = "\n".join(ln.split(";", 1)[0] for ln in self.text.splitlines())
        self.assertNotIn("G_CTRL_VA", code_only)
        # Strict NON_PIPELINED NVC3B5 + FLUSH_SYS DMA helpers from async_ce_nvrm.inc
        self.assertIn("ace_pb_emit_dma_1d_bare", code_only)
        self.assertIn("ace_pb_emit_flush_rel_overwrite", code_only)
        self.assertIn("ace_pb_emit_acq_exec", code_only)
        ace_text = (ROOT / "engine" / "driver" / "async_ce_nvrm.inc").read_text(encoding="utf-8")
        self.assertIn("NVC3B5_DMA_1D_NP", ace_text)
        self.assertIn("0x00000182", ace_text)
        self.assertIn("0x0000000c", ace_text)
        # Uses exact Mind-Git readiness symbol from spec_sass_mindgit.inc
        mg_text = (ROOT / "engine" / "qwen38" / "spec_sass_mindgit.inc").read_text(encoding="utf-8")
        self.assertIn("g_mg_vault_ready:", mg_text)
        self.assertIn("g_mg_vault_ready", code_only)
        self.assertNotIn("g_mg_ready", code_only)
        # Fail-closed guard against stateful GDN in-place mutation
        self.assertIn("SSW_KID_GDN_B8", code_only)
        # Hardware QMD chaining and cache invalidation
        self.assertIn("QMD_DEP0_PTR_OFF", code_only)
        self.assertIn("QMD_DW4_DEP_LINK", code_only)
        self.assertIn("NVC3C0_INV_SHADER_CACHES_NO_WFI", code_only)
        self.assertIn("NVC3C0_INVALIDATE_SKED_CACHES", code_only)
        # Required exported ABI symbols
        for sym in (
            "ssj_init",
            "ssj_ban_add",
            "ssj_ban_contains",
            "ssj_ban_clear",
            "ssj_should_sample",
            "ssj_submit_compare_async",
            "ssj_submit_shadow_qmd",
            "ssj_poll_verdict",
            "ssj_wait_verdict",
            "ssj_handle_fault",
            "ssj_gpu1_run_cmp_sync",
            "g_ssj_rate",
            "g_ssj_fault_flag",
            "g_ssj_checks_run",
            "g_ssj_faults_caught",
            "g_ssj_last_fault_step",
            "g_ssj_last_fault_kid",
            "g_ssj_last_bad_cnt",
            "g_ssj_pending",
            "g_ssj_force_next",
            "g_ssj_abba_qmd_va",
            "g_ssj_ts_a_va",
            "g_ssj_ts_b_va",
        ):
            self.assertIn(f"{sym}:", code_only, f"missing definition for {sym}")
        # Check all non-comment top-level definitions respect ssj_/g_ssj_/msg_ssj_ prefix
        for idx, ln in enumerate(self.text.splitlines(), 1):
            code = ln.split(";", 1)[0].strip()
            lm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):$", code)
            if lm:
                lbl = lm.group(1)
                self.assertTrue(
                    lbl.startswith(("ssj_", "g_ssj_", "msg_ssj_")),
                    f"line {idx}: symbol {lbl!r} does not use ssj_/g_ssj_/msg_ssj_ prefix",
                )

    def test_04_cmp_kernel_decode_hazards_and_check_raw_sm70(self):
        self.assertEqual(len(self.cmp_bytes) % 16, 0)
        n_slots = len(self.cmp_bytes) // 16
        self.assertEqual(n_slots, 128)
        self.assertRegex(self.text, rf"%define\s+SSJ_CMP_SLOTS\s+{n_slots}\b")

        # 1. Lossless decode + re-encode round-trip via toolchain/codec.py
        insns = list(codec.instructions(self.cmp_bytes, base=0, arch="SM70"))
        self.assertEqual(len(insns), n_slots)
        for ins in insns:
            line = ins.text("SM70")
            body, ctrl_txt = line.split(" | ", 1)
            re_word = codec.encode(body, ins.pc, {}, codec.Control.parse(ctrl_txt), arch="SM70")
            orig_word = int.from_bytes(self.cmp_bytes[ins.pc : ins.pc + 16], "little")
            self.assertEqual(re_word, orig_word, f"round-trip mismatch at pc={ins.pc:#x}: {line}")

        # Verify register budget <= 32 GPRs (R0..R31)
        max_reg = -1
        for ins in insns:
            for key, val in ins.values.items():
                if codec.FIELDS[key].kind == "reg" and val != 255:
                    max_reg = max(max_reg, val)
        self.assertLess(max_reg, 32, f"comparator exceeds 32-reg budget (used R{max_reg})")

        # 2. Scoreboard & Law 1..4 static audit via toolchain/hazards.py (0 errors, 0 warnings, 0 notes)
        findings = hazards.audit(insns)
        self.assertEqual(findings, [], f"hazards.audit findings: {findings}")

        # 3. Full CFG RAW + barrier arm-window + MIO WAR audit via toolchain/check_raw_sm70.py
        dis = check_raw_sm70.disassemble_chunk(
            self.cmp_bytes, "builtin", name="ssj_k_cmp_u32_sm70"
        )
        raw_errs, war_errs = check_raw_sm70.analyze_kernel(self.cmp_bytes, dis)
        self.assertEqual(raw_errs, set(), f"check_raw_sm70 RAW errors: {sorted(raw_errs)}")
        self.assertEqual(war_errs, set(), f"check_raw_sm70 WAR errors: {sorted(war_errs)}")

    def test_05_cmp_kernel_simt_functional_oracle(self):
        def run_case(a, b, is_fp16: int, va_a=0x10000000, va_b=0x20000000, va_o=0x30000000):
            n = len(a)
            gmem = emu_sm70.GlobalMemory()
            ba = struct.pack(f"<{n}I", *a) if n else b"\x00" * 16
            bb = struct.pack(f"<{n}I", *b) if n else b"\x00" * 16
            gmem.map_region(va_a, bytearray(ba))
            gmem.map_region(va_b, bytearray(bb))
            gmem.map_region(va_o, bytearray(b"\x5A" * 16))
            cbuf = emu_sm70.ConstantMemory()
            cbuf.write_u64(0x160, va_a)
            cbuf.write_u64(0x168, va_b)
            cbuf.write_u64(0x170, va_o)
            cbuf.write_u32(0x178, n)
            cbuf.write_u32(0x17C, is_fp16)
            emu = emu_sm70.Sm70Emulator(
                self.cmp_bytes,
                gmem=gmem,
                cbuf=cbuf,
                smem_size=1024,
                check_scoreboard=True,
            )
            emu.run_cta((256, 1, 1), (0, 0, 0))
            return struct.unpack("<4I", gmem.read_bytes(va_o, 16))

        cases = [
            ("empty_fp32", [], [], 0),
            ("empty_fp16", [], [], 1),
            ("single_exact_fp32", [0x3F800000], [0x3F800000], 0),
            ("single_1ulp_diff", [0x3F800000], [0x3F800001], 0),
            ("signed_zero_strict", [0x00000000], [0x80000000], 0),
            # FP32 nonfinite (+Inf/-Inf) rejection in matching, golden-only, and candidate-only slots
            ("fp32_matching_pos_inf_rejected", [0x7F800000], [0x7F800000], 0),
            ("fp32_matching_neg_inf_rejected", [0xFF800000], [0xFF800000], 0),
            ("fp32_matching_both_inf_rejected", [0x7F800000, 0xFF800000], [0x7F800000, 0xFF800000], 0),
            ("fp32_golden_only_inf_rejected", [0x3F800000, 0x3F800000], [0x7F800000, 0xFF800000], 0),
            ("fp32_cand_only_inf_rejected", [0x7F800000, 0xFF800000], [0x3F800000, 0x3F800000], 0),
            (
                "fp32_max_finite_zeros_subnormals_clean",
                [0x7F7FFFFF, 0xFF7FFFFF, 0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x807FFFFF],
                [0x7F7FFFFF, 0xFF7FFFFF, 0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x807FFFFF],
                0,
            ),
            ("fp32_matching_nan_caught", [0x7FC00000, 0x3F800000], [0x7FC00000, 0x3F800000], 0),
            ("fp32_snan_mismatch", [0x3F800000, 0x7F800001], [0x3F800000, 0xFFFFFFFF], 0),
            # FP16 nonfinite (+Inf/-Inf) rejection in matching, golden-only, and candidate-only (lo & hi lanes)
            ("fp16_matching_pos_inf_lo_rejected", [0x3C007C00], [0x3C007C00], 1),
            ("fp16_matching_pos_inf_hi_rejected", [0x7C003C00], [0x7C003C00], 1),
            ("fp16_matching_neg_inf_lo_rejected", [0x3C00FC00], [0x3C00FC00], 1),
            ("fp16_matching_neg_inf_hi_rejected", [0xFC003C00], [0xFC003C00], 1),
            ("fp16_matching_both_inf_rejected", [0xFC007C00, 0x7BFF0000], [0xFC007C00, 0x7BFF0000], 1),
            (
                "fp16_golden_only_inf_lo_hi_rejected",
                [0x3C003C00, 0x3C003C00, 0x3C003C00, 0x3C003C00],
                [0x3C007C00, 0x7C003C00, 0x3C00FC00, 0xFC003C00],
                1,
            ),
            (
                "fp16_cand_only_inf_lo_hi_rejected",
                [0x3C007C00, 0x7C003C00, 0x3C00FC00, 0xFC003C00],
                [0x3C003C00, 0x3C003C00, 0x3C003C00, 0x3C003C00],
                1,
            ),
            (
                "fp16_max_finite_zeros_subnormals_clean",
                [0x7BFF7BFF, 0xFBFFFBFF, 0x80000000, 0x03FF0001, 0x83FF8001],
                [0x7BFF7BFF, 0xFBFFFBFF, 0x80000000, 0x03FF0001, 0x83FF8001],
                1,
            ),
            (
                "fp16_lo_hi_nan_caught",
                [0x3C007C01, 0xFE003C00, 0x7E007E00],
                [0x3C003C00, 0x3C003C00, 0x7E007E00],
                1,
            ),
        ]
        # Multi-iteration stride-256 across all 8 warps
        a_f32 = [(i * 0x9E3779B1) & 0x3F7FFFFF for i in range(600)]
        b_f32 = list(a_f32)
        cases.append(("stride256_600_clean_fp32", list(a_f32), list(b_f32), 0))
        b_f32[513] ^= 0x00000004
        b_f32[197] ^= 0x80000000
        b_f32[33] ^= 0x00010000
        a_f32[599] = 0x7FC00001
        b_f32[599] = 0x7FC00001
        cases.append(("stride256_600_multi_warp_fp32", a_f32, b_f32, 0))

        a_f16 = [0x3C003C00] * 515
        b_f16 = list(a_f16)
        a_f16[514] = 0x7C013C00
        b_f16[257] = 0x3C003C01
        a_f16[255] = 0x3C00FC01
        b_f16[255] = 0x3C00FC01
        cases.append(("stride256_515_multi_warp_fp16", a_f16, b_f16, 1))

        for name, a, b, is_fp16 in cases:
            with self.subTest(case=name):
                got = run_case(a, b, is_fp16)
                exp = ref_compare_u32(a, b, is_fp16)
                self.assertEqual(got, exp)
                if name.endswith("_rejected"):
                    self.assertGreater(got[1], 0, f"{name}: nonfinite count must be > 0")
                    self.assertNotEqual(got[2], 0xFFFFFFFF, f"{name}: first_idx must record fault")
                    if "_matching_" in name:
                        self.assertEqual(got[0], 0, f"{name}: matching bit pattern has bad==0")
                elif name.endswith("_clean"):
                    self.assertEqual(got, (0, 0, 0xFFFFFFFF, 0), f"{name}: finite values must stay clean")

        # 64-bit VA carry across 4 GiB boundary (49-bit Volta UVA)
        a_hi = [0x3F800000 + i for i in range(16)]
        b_hi = list(a_hi)
        b_hi[11] ^= 0x00000080
        got = run_case(
            a_hi,
            b_hi,
            0,
            va_a=0x00000020FFFFFFF0,
            va_b=0x00000021FFFFFFF0,
            va_o=0x0000001000002000,
        )
        self.assertEqual(got, ref_compare_u32(a_hi, b_hi, 0))


if __name__ == "__main__":
    unittest.main()
