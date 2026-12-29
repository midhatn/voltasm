#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator & static-auditor tests for Parallel 2-Stage
Batched Register-Resident Exact Top-20 kernel (Upgrade #10b):

  - k_top20_batch_sm70

Verifies:
  1. Source hygiene, MIT SPDX, T20B_-prefix isolation, 0 bar-6, 0 IMNMX,
     0 CRLF, 0 local spills, runtime wiring in serve_scale_runtime.inc with
     -DLMHEAD_T20_LEGACY ablation toggle (preserving k_pr7_top20_merge_sm70
     verbatim), and strict tail-only prefix invariance for BOTH b00590e
     (213 kernels / 1,823,232 B) and Part 10a (216 kernels / 1,849,856 B).
  2. All 4 static SM70 auditors (codec 128-bit round-trip, hazards.audit with
     0 errors / 0 warnings / 0 notes, audit_sass_sm70.audit_blob builtin,
     check_raw_sm70.analyze_kernel 0 RAW / 0 WAR), MaxR <= R45 (regs=48 ->
     5 CTAs/SM), total slots < 768 (12 KiB L0I$), and 0 local spills.
  3. Exact 0-ULP bit-for-bit SASS-vs-SASS parity vs k_pr7_top20_merge_sm70
     (and Python oracle) under check_scoreboard=True and smem_bank_conflicts == 0:
       - Edge cases: N=0, N=4<K (with -Inf & NaN, zero duplicate IDs), N=19,
         K in {0(->20), 1, 5, 20, 30(->20)}, chunk_size=0, grid_x=0, +0.0/-0.0
         IEEE bit preservation, exact ties, NaN->-Inf, +Inf/-Inf, subnormals,
         explicit in_id_va with mixed sentinels, >4 GiB VAs, OOB canaries.
       - 2-stage pipeline (Stage 1 -> ACT_SK_OFF -> Stage 2 -> G_CTRL_VA) across
         multi-row batches B in {1, 4, 8, 16}, rank=0/1 vocab_off={0, 124160},
         non-multiple-of-256 N, and exact production Dual-V100 TP=2 geometry
         (N=124,160, grid_x=80, chunk_size=1,552 -> Stage 2 N=1,600, K=20).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402

F32_NEG_INF_U32 = 0xFF800000
INVALID_ID = 0xFFFFFFFF
SMEM_BYTES_T20 = 0x100
PREFIX_213_BYTES = 1_823_232
PREFIX_213_SHA256 = "4d04a850fc88fec7cb0557f7b3d82894667bdf5fed30c054afddf23501e0dfbf"
PREFIX_216_BYTES = 1_849_856
PREFIX_216_SHA256 = "15a14fcb5757362f448ed9d632ba6bad381668e9402eb1491943c2986a67b068"


def u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_to_u32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def oracle_topk_bits(
    vals_u32: list[int],
    ids_u32: list[int] | None,
    k: int,
    vocab_off: int = 0,
) -> tuple[list[int], list[int]]:
    """Exact SM70 strict total-order Top-K oracle preserving raw IEEE f32 bits.

    Matches k_pr7_top20_merge_sm70 & k_top20_batch_sm70:
      - NaN -> -Inf (0xFF800000), keeping its id
      - Sentinel (id == 0xFFFFFFFF) forced to (-Inf, 0xFFFFFFFF)
      - Strict total order: (f32_val DESC, id_u32 ASC)
      - +0.0f and -0.0f compare equal (tie-broken by id ASC), preserving raw bits
      - Padded to K with (-Inf, 0xFFFFFFFF)
    """
    k_eff = 20 if k == 0 else min(k, 20)
    pairs: list[tuple[float, int, int]] = []
    for i, vu in enumerate(vals_u32):
        iu = (i + vocab_off) & 0xFFFFFFFF if ids_u32 is None else (ids_u32[i] & 0xFFFFFFFF)
        if iu == INVALID_ID:
            pairs.append((float("-inf"), INVALID_ID, F32_NEG_INF_U32))
            continue
        vf = u32_to_f32(vu)
        if math.isnan(vf):
            pairs.append((float("-inf"), iu, F32_NEG_INF_U32))
        else:
            pairs.append((vf, iu, vu & 0xFFFFFFFF))
    pairs.sort(key=lambda t: (-t[0], t[1]))
    out_v: list[int] = []
    out_i: list[int] = []
    for idx in range(k_eff):
        if idx < len(pairs):
            out_v.append(pairs[idx][2])
            out_i.append(pairs[idx][1])
        else:
            out_v.append(F32_NEG_INF_U32)
            out_i.append(INVALID_ID)
    return out_v, out_i


def _load_obj_rodata_and_entries(obj: Path) -> tuple[bytes, dict[str, tuple[int, int]]]:
    entries = audit_sass_sm70.kernel_entries(obj)
    with tempfile.TemporaryDirectory() as td:
        ro = Path(td) / "ro.bin"
        subprocess.check_call(["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(ro)])
        raw = ro.read_bytes()
    by_name: dict[str, tuple[int, int]] = {}
    for idx, (off, name) in enumerate(entries):
        end = entries[idx + 1][0] if idx + 1 < len(entries) else len(raw)
        by_name[name] = (off, end)
    return raw, by_name


def _max_physical_reg_used(insns) -> int:
    max_r = -1
    for insn in insns:
        txt = insn.text("SM70")
        is_wide = "IMAD.WIDE" in txt or ".64" in txt or ".128" in txt
        for tok in re.findall(r"\bR(\d+)\b", txt):
            r = int(tok)
            if r < 255:
                max_r = max(max_r, r)
        # Check 64-bit destination register pairs (IMAD.WIDE writes Rd and Rd+1)
        if is_wide:
            m = re.search(r"IMAD\.WIDE[^\s]*\s+R(\d+),", txt)
            if m:
                r = int(m.group(1))
                if r < 254:
                    max_r = max(max_r, r + 1)
    return max_r


class TestTop20BatchSm70(unittest.TestCase):
    obj_path: Path
    raw_rodata: bytes
    entries: dict[str, tuple[int, int]]
    insns_t20: list
    insns_pr7: list

    @classmethod
    def setUpClass(cls) -> None:
        cls.obj_path = REPO_ROOT / "build/kernels_all_q38.o"
        if not cls.obj_path.is_file() or not shutil.which("nm") or not shutil.which("objcopy"):
            raise unittest.SkipTest("requires built build/kernels_all_q38.o, nm, and objcopy")
        cls.raw_rodata, cls.entries = _load_obj_rodata_and_entries(cls.obj_path)
        off, end = cls.entries["k_top20_batch_sm70"]
        cls.code_t20 = cls.raw_rodata[off:end]
        cls.insns_t20 = list(codec.instructions(cls.code_t20, base=off, arch="SM70"))
        off_p, end_p = cls.entries["k_pr7_top20_merge_sm70"]
        cls.code_pr7 = cls.raw_rodata[off_p:end_p]
        cls.insns_pr7 = list(codec.instructions(cls.code_pr7, base=off_p, arch="SM70"))

    def _run_t20(
        self,
        mem: emu_sm70.GlobalMemory,
        grid: tuple[int, int, int],
        out_val_va: int,
        out_id_va: int,
        in_val_va: int,
        in_id_va: int,
        n: int,
        k: int,
        vocab_off: int,
        grid_x: int,
        chunk_size: int,
    ):
        cbuf = emu_sm70.ConstantMemory()
        cbuf.write_u64(0x160, out_val_va)
        cbuf.write_u64(0x168, out_id_va)
        cbuf.write_u64(0x170, in_val_va)
        cbuf.write_u64(0x178, in_id_va)
        cbuf.write_u32(0x180, n)
        cbuf.write_u32(0x184, k)
        cbuf.write_u32(0x188, vocab_off)
        cbuf.write_u32(0x18C, grid_x)
        cbuf.write_u32(0x190, chunk_size)
        sim = emu_sm70.Sm70Emulator(
            self.code_t20,
            cbuf=cbuf,
            gmem=mem,
            smem_size=SMEM_BYTES_T20,
            check_scoreboard=True,
        )
        stats = sim.run_grid(grid=grid, block=(256, 1, 1))
        self.assertEqual(
            stats.smem_bank_conflicts,
            0,
            f"SMEM bank conflicts in k_top20_batch_sm70: {stats}",
        )
        return stats

    def _run_pr7(
        self,
        mem: emu_sm70.GlobalMemory,
        B: int,
        out_val_va: int,
        out_id_va: int,
        val_a_va: int,
        id_a_va: int,
        n_a: int,
        k: int,
        vocab_off_a: int,
    ) -> None:
        cbuf = emu_sm70.ConstantMemory()
        cbuf.write_u64(0x160, out_val_va)
        cbuf.write_u64(0x168, out_id_va)
        cbuf.write_u64(0x170, val_a_va)
        cbuf.write_u64(0x178, id_a_va)
        cbuf.write_u64(0x180, 0)
        cbuf.write_u64(0x188, 0)
        cbuf.write_u32(0x190, n_a)
        cbuf.write_u32(0x194, 0)
        cbuf.write_u32(0x198, k)
        cbuf.write_u32(0x19C, vocab_off_a)
        cbuf.write_u32(0x1A0, 0)
        sim = emu_sm70.Sm70Emulator(
            self.code_pr7,
            cbuf=cbuf,
            gmem=mem,
            smem_size=0x400,
            max_steps=500_000,
            check_scoreboard=True,
        )
        sim.run_grid(grid=(B, 1, 1), block=(256, 1, 1))

    def test_01_source_hygiene_and_prefix_invariance(self) -> None:
        ksrc_path = REPO_ROOT / "engine/kernels/kernels_batch_top20_sm70.asm"
        ksrc_bytes = ksrc_path.read_bytes()
        self.assertNotIn(b"\r\n", ksrc_bytes, "CRLF line endings in kernels_batch_top20_sm70.asm")
        ksrc = ksrc_bytes.decode("utf-8")
        self.assertIn("SPDX-License-Identifier: MIT", ksrc)
        self.assertIn("global k_top20_batch_sm70", ksrc)
        self.assertNotIn("IMNMX", ksrc)
        self.assertNotIn("S_STL", ksrc)
        self.assertNotIn("S_LDL", ksrc)
        self.assertIsNone(re.search(r"CTRL_(?:WR|RD|WR_RD_WAIT)\(\s*6\b", ksrc), "bar 6 forbidden")
        for m in re.finditer(r"^\s*%macro\s+(\S+)", ksrc, re.MULTILINE):
            self.assertTrue(
                m.group(1).startswith("T20B_"),
                f"unprefixed macro {m.group(1)} in kernels_batch_top20_sm70.asm",
            )

        # Tail-only inclusion in kernels_all_q38.asm
        all_src = (REPO_ROOT / "engine/kernels/kernels_all_q38.asm").read_text(encoding="utf-8")
        idx_bn32 = all_src.index('%include "kernels_bn32_v2_sm70.asm"')
        idx_t20 = all_src.index('%include "kernels_batch_top20_sm70.asm"')
        self.assertGreater(idx_t20, idx_bn32)

        # Runtime wiring + -DLMHEAD_T20_LEGACY ablation toggle in serve_scale_runtime.inc
        scale_src = (REPO_ROOT / "engine/qwen38/serve_scale_runtime.inc").read_text(encoding="utf-8")
        self.assertIn("%ifdef LMHEAD_T20_LEGACY", scale_src)
        self.assertIn("PBT_Q   k_pr7_top20_merge_sm70, ecx, 1, 256, 56, 0x400", scale_src)
        self.assertIn("PBT_Q   k_top20_batch_sm70, 80, ecx, 256, 48, 0x100", scale_src)
        self.assertIn("PBT_Q   k_top20_batch_sm70, 1, ecx, 256, 48, 0x100", scale_src)
        self.assertIn("mov     dword [rdx + 0x190], 1552", scale_src)
        self.assertIn("mov     dword [rdx + 0x180], 1600", scale_src)

        # Strict prefix invariance for BOTH b00590e (213 kernels) AND Part 10a (216 kernels)
        self.assertGreater(len(self.raw_rodata), PREFIX_216_BYTES)
        sha213 = hashlib.sha256(self.raw_rodata[:PREFIX_213_BYTES]).hexdigest()
        sha216 = hashlib.sha256(self.raw_rodata[:PREFIX_216_BYTES]).hexdigest()
        self.assertEqual(sha213, PREFIX_213_SHA256, "b00590e 213-kernel prefix mutated!")
        self.assertEqual(sha216, PREFIX_216_SHA256, "Part 10a 216-kernel prefix mutated!")
        off_t20, _ = self.entries["k_top20_batch_sm70"]
        self.assertGreaterEqual(off_t20, PREFIX_216_BYTES)

    def test_02_static_sm70_auditors_all_4_pass(self) -> None:
        off, end = self.entries["k_top20_batch_sm70"]
        chunk = self.raw_rodata[off:end]
        insns = self.insns_t20
        slots = len(insns)
        self.assertLess(slots, 768, f"L0I$ budget exceeded: {slots} >= 768")

        # 1. 128-bit round-trip
        text = "\n".join(i.text("SM70") for i in insns)
        self.assertEqual(codec.assemble(text, arch="SM70", base=off), chunk)

        # 2. Zero local spills & Volta SM70 Reserved-Register Rule (regs=48 => MaxR <= R45)
        for i in insns:
            t = i.text("SM70")
            self.assertNotIn("STL", t)
            self.assertNotIn("LDL", t)
            self.assertNotIn("IMNMX", t)
        max_r = _max_physical_reg_used(insns)
        self.assertLessEqual(max_r, 45, f"MaxR=R{max_r} violates regs=48 reserved-reg rule (<=45)")

        # 3. hazards.audit: 0 errors, 0 warnings, 0 notes
        findings = hazards.audit(insns)
        self.assertEqual(findings, [], f"hazards.audit findings: {findings}")

        # 4. audit_sass_sm70 + check_raw_sm70: 0 RAW, 0 WAR
        n_k, n_s, n_b, backend = audit_sass_sm70.audit_blob(
            chunk, [(0, "k_top20_batch_sm70")], disasm_mode="builtin"
        )
        self.assertEqual((n_k, n_s, n_b, backend), (1, slots, len(chunk), "builtin"))
        dis = check_raw_sm70.disassemble_chunk(chunk, "builtin", name="k_top20_batch_sm70")
        raw_errs, war_errs = check_raw_sm70.analyze_kernel(chunk, dis)
        self.assertEqual(raw_errs, set(), f"RAW hazards: {raw_errs}")
        self.assertEqual(war_errs, set(), f"WAR hazards: {war_errs}")

    def test_03_single_stage_edge_cases_bitexact_vs_pr7(self) -> None:
        # Subtest A: N=0, N=4 (-Inf, NaN, -Inf -> 0 dup IDs), N=19, K in {0, 1, 5, 20, 30}
        #            plus +0.0/-0.0 raw bit preservation, subnormals, +Inf, exact ties, >4 GiB VAs!
        cases = [
            ("empty_N0", [], None, 20, 0, 1, 0),
            (
                "small_N4_nan_neginf",
                [f32_to_u32(1.0), F32_NEG_INF_U32, 0x7FC00001, F32_NEG_INF_U32],
                [10, 20, 30, 40],
                5,
                0,
                1,
                0,
            ),
            (
                "N19_signed_zeros_and_infs",
                [
                    0x80000000,  # -0.0f at idx 0
                    0x00000000,  # +0.0f at idx 1
                    0x00000000,  # +0.0f at idx 2
                    0x80000000,  # -0.0f at idx 3
                    0x7F800000,  # +Inf  at idx 4
                    0x7F800000,  # +Inf  at idx 5
                    0x7FC00000,  # qNaN  at idx 6
                    0xFFA00001,  # sNaN  at idx 7
                    F32_NEG_INF_U32,  # -Inf at idx 8
                    0x00000001,  # min +subnormal
                    0x80000001,  # min -subnormal
                    f32_to_u32(3.5),
                    f32_to_u32(3.5),
                    f32_to_u32(-3.5),
                    f32_to_u32(12.25),
                    f32_to_u32(12.25),
                    f32_to_u32(12.25),
                    f32_to_u32(-1e30),
                    f32_to_u32(1e30),
                ],
                None,
                20,
                124160,
                0,  # grid_x=0 -> 1
                0,  # chunk_size=0 -> min(N, 2048)
            ),
            (
                "explicit_ids_with_sentinels_K_clamp",
                [f32_to_u32(99.0), f32_to_u32(5.0), f32_to_u32(5.0), f32_to_u32(-2.0), f32_to_u32(100.0)],
                [INVALID_ID, 500, 100, 200, INVALID_ID],
                30,  # clamped -> 20
                0,
                1,
                2048,
            ),
            (
                "K_zero_defaults_20_and_K1",
                [f32_to_u32(float(i % 7) - 3.0) for i in range(600)],
                None,
                0,  # defaults -> 20
                0,
                1,
                600,
            ),
            (
                "K1_single_max",
                [f32_to_u32(float((i * 37) % 101) * 0.1) for i in range(777)],
                None,
                1,
                124160,
                1,
                777,
            ),
        ]

        canary = b"\xA5\x5A\xDE\xAD" * 16  # 64 B guard
        for name, vals_u32, ids_u32, k_arg, voff, gx, csz in cases:
            with self.subTest(case=name):
                n = len(vals_u32)
                k_eff = 20 if k_arg == 0 else min(k_arg, 20)
                mem = emu_sm70.GlobalMemory()
                # Exercise >4 GiB VAs on every buffer!
                in_v_va = 0x1_1000_0000
                in_i_va = 0x1_2000_0000 if ids_u32 is not None else 0
                ov_va = 0x2_3000_0040
                oi_va = 0x2_4000_0040
                pr7_ov = 0x2_5000_0000
                pr7_oi = 0x2_6000_0000

                if n > 0:
                    mem.map_region(in_v_va, struct.pack(f"<{n}I", *vals_u32), readonly=True)
                else:
                    mem.map_region(in_v_va, bytes(16), readonly=True)
                if ids_u32 is not None:
                    mem.map_region(in_i_va, struct.pack(f"<{n}I", *ids_u32), readonly=True)

                # Surround outputs with OOB canaries
                mem.map_region(ov_va - 64, canary + bytes(k_eff * 4) + canary)
                mem.map_region(oi_va - 64, canary + bytes(k_eff * 4) + canary)

                self._run_t20(
                    mem,
                    grid=(1, 1, 1),
                    out_val_va=ov_va,
                    out_id_va=oi_va,
                    in_val_va=in_v_va,
                    in_id_va=in_i_va,
                    n=n,
                    k=k_arg,
                    vocab_off=voff,
                    grid_x=gx,
                    chunk_size=csz,
                )

                # Verify zero OOB writes
                self.assertEqual(mem.read_raw(ov_va - 64, 64), canary)
                self.assertEqual(mem.read_raw(ov_va + k_eff * 4, 64), canary)
                self.assertEqual(mem.read_raw(oi_va - 64, 64), canary)
                self.assertEqual(mem.read_raw(oi_va + k_eff * 4, 64), canary)

                got_v = list(struct.unpack(f"<{k_eff}I", mem.read_raw(ov_va, k_eff * 4)))
                got_i = list(struct.unpack(f"<{k_eff}I", mem.read_raw(oi_va, k_eff * 4)))
                exp_v, exp_i = oracle_topk_bits(vals_u32, ids_u32, k_arg, vocab_off=voff)
                self.assertEqual(got_i, exp_i, f"{name}: IDs mismatch")
                self.assertEqual(got_v, exp_v, f"{name}: raw f32 bits mismatch")

                # When no invalid sentinels in input, also cross-check bit-for-bit against k_pr7_top20_merge_sm70!
                if ids_u32 is None or INVALID_ID not in ids_u32:
                    mem.map_region(pr7_ov, k_eff * 4)
                    mem.map_region(pr7_oi, k_eff * 4)
                    self._run_pr7(mem, 1, pr7_ov, pr7_oi, in_v_va, in_i_va, n, k_eff, voff)
                    ref_v = list(struct.unpack(f"<{k_eff}I", mem.read_raw(pr7_ov, k_eff * 4)))
                    ref_i = list(struct.unpack(f"<{k_eff}I", mem.read_raw(pr7_oi, k_eff * 4)))
                    self.assertEqual(got_i, ref_i, f"{name}: IDs vs k_pr7_top20_merge_sm70")
                    self.assertEqual(got_v, ref_v, f"{name}: vals vs k_pr7_top20_merge_sm70")

    def test_04_two_stage_pipeline_multi_batch_and_prod_geometry(self) -> None:
        rng = random.Random(20261229)
        canary = b"\x5C\xC5\xBE\xEF" * 16

        # (label, B, N, grid_x, chunk_size, K, vocab_off, compare_pr7)
        configs = [
            ("B4_rank0_chunk1552", 4, 4 * 1552, 4, 1552, 20, 0, True),
            ("B4_rank1_chunk1552", 4, 4 * 1552, 4, 1552, 20, 124160, True),
            ("B8_non_mult_tail", 8, 5000, 4, 1280, 20, 124160, True),
            ("B16_full_T8b_batch", 16, 2 * 1552, 2, 1552, 20, 124160, True),
            # Exact Dual-V100 TP=2 VOCAB_HALF=124,160 = 80 * 1,552 production geometry!
            ("B1_prod_124160_80cta", 1, 124160, 80, 1552, 20, 124160, False),
        ]

        for label, B, N, grid_x, chunk_size, K, vocab_off, compare_pr7 in configs:
            with self.subTest(config=label):
                rows_u32: list[list[int]] = []
                flat_bytes = bytearray()
                for b in range(B):
                    if N <= 8192:
                        row = [f32_to_u32(rng.uniform(-12.0, 12.0)) for _ in range(N)]
                    else:
                        # Fast deterministic fill for N=124,160 with dense top-K competition across all 80 CTAs
                        row = [f32_to_u32(-10.0 + ((i * 2654435761) & 0xFFFF) * (15.0 / 65535.0)) for i in range(N)]
                        # Inject 120 high competing logits scattered across all 80 chunks
                        for m in range(120):
                            pos = (m * 1031 + b * 17) % N
                            row[pos] = f32_to_u32(10.0 + (m % 25) * 0.5)

                    # Inject cross-CTA exact ties, NaNs, +0.0/-0.0, -Inf, and boundary elements
                    row[0] = f32_to_u32(25.0)
                    row[N - 1] = f32_to_u32(25.0)  # tie with idx 0 -> idx 0 must beat N-1!
                    if chunk_size < N:
                        row[chunk_size - 1] = f32_to_u32(25.0)
                        row[chunk_size] = f32_to_u32(30.0 + b)  # exact global winner on CTA boundary
                    row[min(7, N - 1)] = 0x7FC00001  # NaN
                    row[min(255, N - 1)] = F32_NEG_INF_U32
                    row[min(256, N - 1)] = 0x80000000  # -0.0f
                    row[min(257, N - 1)] = 0x00000000  # +0.0f
                    rows_u32.append(row)
                    flat_bytes.extend(struct.pack(f"<{N}I", *row))

                mem = emu_sm70.GlobalMemory()
                in_va = 0x1_0000_0000
                sk_v_va = 0x1_4000_0000  # simulates ACT_SK_OFF
                sk_i_va = sk_v_va + 0x100000  # simulates ACT_SK_OFF + 0x100000
                out_v_va = 0x2_0000_0040
                out_i_va = 0x2_1000_0040

                n_stage2 = grid_x * K
                mem.map_region(in_va, bytes(flat_bytes), readonly=True)
                mem.map_region(sk_v_va, B * n_stage2 * 4)
                mem.map_region(sk_i_va, B * n_stage2 * 4)
                mem.map_region(out_v_va - 64, canary + bytes(B * K * 4) + canary)
                mem.map_region(out_i_va - 64, canary + bytes(B * K * 4) + canary)

                # Stage 1: grid=(grid_x, B, 1)
                self._run_t20(
                    mem,
                    grid=(grid_x, B, 1),
                    out_val_va=sk_v_va,
                    out_id_va=sk_i_va,
                    in_val_va=in_va,
                    in_id_va=0,
                    n=N,
                    k=K,
                    vocab_off=vocab_off,
                    grid_x=grid_x,
                    chunk_size=chunk_size,
                )

                # Stage 2: grid=(1, B, 1)
                self._run_t20(
                    mem,
                    grid=(1, B, 1),
                    out_val_va=out_v_va,
                    out_id_va=out_i_va,
                    in_val_va=sk_v_va,
                    in_id_va=sk_i_va,
                    n=n_stage2,
                    k=K,
                    vocab_off=0,
                    grid_x=1,
                    chunk_size=n_stage2,
                )

                # Guard canaries intact
                self.assertEqual(mem.read_raw(out_v_va - 64, 64), canary)
                self.assertEqual(mem.read_raw(out_v_va + B * K * 4, 64), canary)
                self.assertEqual(mem.read_raw(out_i_va - 64, 64), canary)
                self.assertEqual(mem.read_raw(out_i_va + B * K * 4, 64), canary)

                # Cross-check vs Python exact oracle (raw u32 IEEE bits & IDs)
                for b in range(B):
                    got_v = list(struct.unpack(f"<{K}I", mem.read_raw(out_v_va + b * K * 4, K * 4)))
                    got_i = list(struct.unpack(f"<{K}I", mem.read_raw(out_i_va + b * K * 4, K * 4)))
                    exp_v, exp_i = oracle_topk_bits(rows_u32[b], None, K, vocab_off=vocab_off)
                    self.assertEqual(got_i, exp_i, f"{label} row={b}: IDs vs oracle")
                    self.assertEqual(got_v, exp_v, f"{label} row={b}: raw f32 bits vs oracle")

                # Direct SASS-vs-SASS identity against k_pr7_top20_merge_sm70!
                if compare_pr7:
                    pr7_v_va = 0x2_2000_0000
                    pr7_i_va = 0x2_3000_0000
                    mem.map_region(pr7_v_va, B * K * 4)
                    mem.map_region(pr7_i_va, B * K * 4)
                    self._run_pr7(mem, B, pr7_v_va, pr7_i_va, in_va, 0, N, K, vocab_off)
                    self.assertEqual(
                        mem.read_raw(out_v_va, B * K * 4),
                        mem.read_raw(pr7_v_va, B * K * 4),
                        f"{label}: 2-stage vals != k_pr7_top20_merge_sm70",
                    )
                    self.assertEqual(
                        mem.read_raw(out_i_va, B * K * 4),
                        mem.read_raw(pr7_i_va, B * K * 4),
                        f"{label}: 2-stage IDs != k_pr7_top20_merge_sm70",
                    )


if __name__ == "__main__":
    unittest.main()
